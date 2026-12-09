#!/usr/bin/env python3
"""
DDP Live Migration Example - 4 Worker Version

Demonstrates live worker migration with a 4-worker DDP job:
- A, B, C, D train together (world_size=4)
- Migration triggered: All workers checkpoint
  - A (rank 0) sends checkpoint to E via RDMA
  - B, C, D save checkpoints to local memory
- All destroy process group
- A exits
- B, C, D, E reform process group (world_size=4)
- All continue training

Rank reassignment after migration:
- A (rank 0): exits
- B (rank 1) -> rank 0 (new master)
- C (rank 2) -> rank 1
- D (rank 3) -> rank 2
- E (new)    -> rank 3

Usage:
    See tests/distributed_4worker/README.md for full instructions.
"""

import argparse
import asyncio
import os
import sys
import time
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.rdma_checkpoint import CheckpointServer
from src.rdma_checkpoint.elastic_coordinator import ElasticMigrationCoordinator
from src.rdma_checkpoint.live_migration import (
    ExternalBarrier,
    create_full_checkpoint,
    restore_from_checkpoint,
)


# Simple model for demonstration
class SimpleModel(nn.Module):
    def __init__(self, hidden_size=1024):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.ReLU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )

    def forward(self, x):
        return self.layers(x)


# Dummy dataset
class DummyDataset(Dataset):
    def __init__(self, size=1000, hidden_size=1024):
        self.size = size
        self.hidden_size = hidden_size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return torch.randn(self.hidden_size), torch.randn(self.hidden_size)


def training_loop(
    ddp_model: DDP,
    optimizer: torch.optim.Optimizer,
    dataloader: DataLoader,
    args,
    device: torch.device,
    rank: int,
    world_size: int,
    start_step: int = 0,
    start_epoch: int = 0,
    start_batch_idx: int = 0,
    signal_coordinator: Optional[ElasticMigrationCoordinator] = None,
    handle_migration: bool = True,
):
    """
    Training loop with migration support for N workers.
    """
    step = start_step
    epoch = start_epoch

    print(f"\n[Rank {rank}] Starting training from step={step}, epoch={epoch}, batch_idx={start_batch_idx}...")

    for epoch in range(start_epoch, args.epochs):
        if isinstance(dataloader.sampler, DistributedSampler):
            dataloader.sampler.set_epoch(epoch)

        for batch_idx, (x, y) in enumerate(dataloader):
            # Skip batches we've already processed
            if epoch == start_epoch and batch_idx < start_batch_idx:
                continue

            x = x.to(device)

            optimizer.zero_grad()
            output = ddp_model(x)
            loss = output.mean()
            loss.backward()
            optimizer.step()

            step += 1

            if step % 10 == 0:
                print(f"  [Rank {rank}] Step {step}, Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.6f}")

            # Check for migration signal (only if enabled)
            if handle_migration and signal_coordinator:
                local_migration = signal_coordinator.check_migration_triggered()

                # Gather migration status from ALL ranks
                all_migration_info = [None] * world_size
                my_migration_info = None
                if local_migration:
                    my_migration_info = {
                        "destination_host": local_migration.destination_host,
                        "destination_port": local_migration.destination_port,
                        "triggered_by_rank": rank,
                    }
                dist.all_gather_object(all_migration_info, my_migration_info)

                # Check if ANY rank triggered migration
                migration_info = None
                for info in all_migration_info:
                    if info is not None:
                        migration_info = info
                        break

                if migration_info is not None:
                    dest_host = migration_info["destination_host"]
                    dest_port = migration_info["destination_port"]
                    triggered_by = migration_info.get("triggered_by_rank", 0)
                    print(f"\n[Rank {rank}] Migration triggered by rank {triggered_by}!")
                    print(f"  Destination: {dest_host}:{dest_port}")

                    # Rank 0 migrates, others stay
                    is_migrating = (rank == 0)

                    if is_migrating:
                        print(f"  [Rank {rank}] I am MIGRATING -> sending checkpoint to E")
                    else:
                        print(f"  [Rank {rank}] I am STAYING -> saving checkpoint to memory")

                    # Create checkpoint
                    checkpoint = create_full_checkpoint(
                        model=ddp_model,
                        optimizer=optimizer,
                        dataloader=dataloader,
                        step=step,
                        epoch=epoch,
                        batch_idx=batch_idx,
                    )

                    # Handle migration based on role
                    return handle_migration_event(
                        args=args,
                        rank=rank,
                        world_size=world_size,
                        is_migrating=is_migrating,
                        checkpoint=checkpoint,
                        dest_host=dest_host,
                        dest_port=dest_port,
                        device=device,
                    )

            time.sleep(0.05)

    print(f"\n[Rank {rank}] Training complete")
    return step, epoch


def handle_migration_event(
    args,
    rank: int,
    world_size: int,
    is_migrating: bool,
    checkpoint: Dict[str, Any],
    dest_host: str,
    dest_port: int,
    device: torch.device,
):
    """
    Handle migration event for N-worker setup.

    For 4-worker case:
    - Rank 0 (migrating): sends checkpoint to E, exits
    - Ranks 1, 2, 3 (staying): save to memory, reform with E

    After migration, ranks shift:
    - Old rank 1 -> new rank 0 (master)
    - Old rank 2 -> new rank 1
    - Old rank 3 -> new rank 2
    - E -> new rank 3
    """
    from torch.distributed import checkpoint as dcp

    # Step 1: Sync all workers before checkpoint
    print(f"  [Rank {rank}] Syncing before checkpoint...")
    dist.barrier()

    # Step 2: Destroy process group so each rank saves independently
    print(f"  [Rank {rank}] Destroying process group...")
    dist.destroy_process_group()

    # Step 3: Save checkpoint
    if is_migrating:
        # Migrating worker: send to replacement via RDMA
        print(f"  [Rank {rank}] Sending checkpoint to {dest_host}:{dest_port}...")
        from src.rdma_checkpoint.writer import RDMACheckpointWriter

        writer = RDMACheckpointWriter(remote_host=dest_host, remote_port=dest_port)
        dcp.save(checkpoint, storage_writer=writer)
        print(f"  [Rank {rank}] Checkpoint sent!")
    else:
        # Staying worker: save to memory
        print(f"  [Rank {rank}] Saving checkpoint to memory...")
        # Store in a global for later retrieval
        global _saved_checkpoint
        _saved_checkpoint = checkpoint
        print(f"  [Rank {rank}] Checkpoint saved to memory")

    # Step 4: External barrier for all original workers (N workers)
    print(f"  [Rank {rank}] Waiting for all workers to complete checkpoint...")
    barrier = ExternalBarrier(
        host=args.rendezvous_host,
        port=args.rendezvous_port,
        world_size=world_size,
        rank=rank,
        is_master=(rank == 0),
    )
    barrier.barrier("checkpoint_complete")
    print(f"  [Rank {rank}] All workers completed checkpoint")

    if is_migrating:
        # Migrating worker exits
        print(f"  [Rank {rank}] Exiting...")
        sys.exit(0)

    # Step 5: Staying workers wait for new worker (E) to be ready
    # E will create the barrier as master
    new_rank = rank - 1  # Shift down since rank 0 left
    print(f"  [Rank {rank}] I am now rank {new_rank}, waiting for new worker E...")

    barrier2 = ExternalBarrier(
        host=dest_host,  # E's IP - where the barrier master is
        port=args.rendezvous_port,
        world_size=world_size,  # Still 4 workers
        rank=new_rank,
        is_master=False,  # E is master
    )
    # Use barrier() (signal + wait) instead of just wait_for_all()
    # All workers must signal AND wait for proper coordination
    barrier2.barrier("new_worker_ready", timeout=120.0)
    print(f"  [Rank {new_rank}] New worker E is ready!")

    # Step 6: Reform process group
    print(f"  [Rank {new_rank}] Initializing new process group...")
    init_method = f"tcp://{args.new_master_addr}:{args.new_master_port}"
    print(f"    init_method: {init_method}")

    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=world_size,
        rank=new_rank,
    )
    print(f"  [Rank {new_rank}] Process group initialized!")

    # Step 7: Create fresh model and restore BEFORE DDP wrapping
    # IMPORTANT: Must restore weights before DDP because DDP broadcasts from rank 0
    print(f"  [Rank {new_rank}] Creating fresh model...")
    model = SimpleModel(args.hidden_size).to(device)

    # Restore model weights BEFORE DDP wrapping to prevent broadcast overwrite
    print(f"  [Rank {new_rank}] Restoring model weights before DDP...")
    print(f"  [Rank {new_rank}] DEBUG: Checkpoint weight sum: {_saved_checkpoint['model']['layers.0.weight'].sum().item():.2f}")
    model.load_state_dict(_saved_checkpoint["model"])
    print(f"  [Rank {new_rank}] DEBUG: Model weight sum after restore: {model.layers[0].weight.data.sum().item():.2f}")

    # Now wrap with DDP - all ranks should have same weights, so broadcast is a no-op
    ddp_model = DDP(model)

    # Create optimizer and restore its state
    optimizer = torch.optim.Adam(ddp_model.parameters(), lr=0.001)
    optimizer.load_state_dict(_saved_checkpoint["optimizer"])

    # Create fresh dataloader with new rank
    dataset = DummyDataset(size=1000, hidden_size=args.hidden_size)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=new_rank, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    # Restore remaining state (RNG, dataloader)
    print(f"  [Rank {new_rank}] Restoring remaining state...")
    training_state = _saved_checkpoint["training_state"]

    # Restore RNG state
    import numpy as np
    import random
    if "rng_state" in _saved_checkpoint:
        torch.set_rng_state(_saved_checkpoint["rng_state"]["torch"])
        if _saved_checkpoint["rng_state"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(_saved_checkpoint["rng_state"]["cuda"])
        np.random.set_state(_saved_checkpoint["rng_state"]["numpy"])
        random.setstate(_saved_checkpoint["rng_state"]["python"])

    # Restore dataloader state
    if "dataloader" in _saved_checkpoint and _saved_checkpoint["dataloader"]["sampler_epoch"] is not None:
        if hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(_saved_checkpoint["dataloader"]["sampler_epoch"])

    # Step 8: Continue training (no more migration handling)
    print(f"  [Rank {new_rank}] Resuming training...")
    return training_loop(
        ddp_model=ddp_model,
        optimizer=optimizer,
        dataloader=dataloader,
        args=args,
        device=device,
        rank=new_rank,
        world_size=world_size,
        start_step=training_state["step"],
        start_epoch=training_state["epoch"],
        start_batch_idx=training_state["batch_idx"],
        signal_coordinator=None,
        handle_migration=False,  # No more migration after reform
    )


def train_mode(args):
    """
    Training mode: Workers A, B, C, D train together.
    """
    rank = args.rank
    world_size = args.world_size

    # Initialize process group
    init_method = f"tcp://{args.master_addr}:{args.master_port}"
    print(f"Initializing process group: {init_method}, rank={rank}, world_size={world_size}")

    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=world_size,
        rank=rank,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    print(f"\n=== Rank {rank}/{world_size} Training Mode (DDP) ===")
    print(f"  PID: {os.getpid()}")
    print(f"  Device: {device}")

    # Create model
    model = SimpleModel(args.hidden_size).to(device)
    ddp_model = DDP(model)
    optimizer = torch.optim.Adam(ddp_model.parameters(), lr=0.001)

    # Create dataloader
    dataset = DummyDataset(size=1000, hidden_size=args.hidden_size)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    # Setup migration signal handler
    signal_coordinator = ElasticMigrationCoordinator(rank=rank, world_size=world_size)
    signal_coordinator.install_signal_handler()  # Actually install the handler!
    print(f"  Migration signal handler installed")
    print(f"  To trigger: kill -USR1 {os.getpid()}")

    # Training loop
    training_loop(
        ddp_model=ddp_model,
        optimizer=optimizer,
        dataloader=dataloader,
        args=args,
        device=device,
        rank=rank,
        world_size=world_size,
        signal_coordinator=signal_coordinator,
        handle_migration=True,
    )

    if dist.is_initialized():
        dist.destroy_process_group()


async def join_mode(args):
    """
    Join mode: Worker E waits for checkpoint, then joins B, C, D.
    """
    print(f"\n=== New Worker Join Mode (DDP) ===")
    print(f"  Checkpoint port: {args.checkpoint_port}")
    print(f"  Will join as rank 3 after migration")

    # Start checkpoint server as a background task (start() runs forever)
    print(f"\n[1/5] Starting checkpoint server...")
    server = CheckpointServer(port=args.checkpoint_port)
    server_task = asyncio.create_task(server.start())

    # Give the server a moment to start listening
    await asyncio.sleep(0.5)
    print(f"  Waiting for checkpoint from migrating worker...")

    # Wait for checkpoint
    while len(server._checkpoints) == 0:
        await asyncio.sleep(0.5)

    checkpoint_id = list(server._checkpoints.keys())[0]
    print(f"  Received checkpoint: {checkpoint_id}")

    # Initialize device
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Load checkpoint
    print(f"\n[2/5] Loading checkpoint...")
    from torch.distributed import checkpoint as dcp
    from src.rdma_checkpoint.local_reader import LocalCheckpointReader

    reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)

    # Create model and optimizer
    model = SimpleModel(args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Step optimizer once to populate state structure
    dummy_input = torch.randn(1, args.hidden_size, device=device)
    dummy_output = model(dummy_input)
    dummy_loss = dummy_output.sum()
    dummy_loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # Initialize checkpoint structure
    import numpy as np
    import random
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "training_state": {"step": 0, "epoch": 0, "batch_idx": 0},
        "dataloader": {"sampler_epoch": None},
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    # DEBUG: Check model weights BEFORE dcp.load
    weight_before = model.layers[0].weight.data.sum().item()
    print(f"  DEBUG: Weight sum BEFORE dcp.load: {weight_before:.2f}")

    dcp.load(checkpoint, storage_reader=reader)

    # DEBUG: Check checkpoint dict AFTER dcp.load
    ckpt_weight = checkpoint["model"]["layers.0.weight"].sum().item()
    model_weight_after = model.layers[0].weight.data.sum().item()
    print(f"  DEBUG: Checkpoint dict weight sum: {ckpt_weight:.2f}")
    print(f"  DEBUG: Model weight sum AFTER dcp.load (should be unchanged): {model_weight_after:.2f}")
    print(f"  Checkpoint loaded: step={checkpoint['training_state'].get('step', 0)}")

    # Signal ready to staying workers (B, C, D)
    # E is the master for this barrier
    print(f"\n[3/5] Signaling ready to staying workers...")
    new_rank = args.world_size - 1  # E joins as rank 3 (last rank)

    barrier = ExternalBarrier(
        host=args.rendezvous_host,  # E's own IP
        port=args.rendezvous_port,
        world_size=args.world_size,
        rank=new_rank,
        is_master=True,  # E is master
    )
    # Use barrier() (signal + wait) instead of just signal_ready()
    # All workers must signal AND wait for proper coordination
    barrier.barrier("new_worker_ready", timeout=120.0)
    print(f"  All workers ready at barrier (rank {new_rank})")

    # Initialize process group
    print(f"\n[4/5] Initializing process group...")
    init_method = f"tcp://{args.new_master_addr}:{args.new_master_port}"
    print(f"  init_method: {init_method}")

    # IMPORTANT: Restore model weights BEFORE DDP wrapping
    # DDP broadcasts parameters from rank 0, so all ranks must have correct weights first
    print(f"  Restoring model weights before DDP...")
    print(f"  DEBUG: Checkpoint weight sum: {checkpoint['model']['layers.0.weight'].sum().item():.2f}")
    model.load_state_dict(checkpoint["model"])
    print(f"  DEBUG: Model weight sum after restore: {model.layers[0].weight.data.sum().item():.2f}")

    # Restore optimizer state
    optimizer.load_state_dict(checkpoint["optimizer"])

    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=args.world_size,
        rank=new_rank,
    )
    print(f"  Process group initialized as rank {new_rank}")

    # Now wrap with DDP - all ranks have same weights, broadcast is safe
    ddp_model = DDP(model)

    # Create dataloader with correct rank
    dataset = DummyDataset(size=1000, hidden_size=args.hidden_size)
    sampler = DistributedSampler(dataset, num_replicas=args.world_size, rank=new_rank, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    # Restore remaining state (RNG, dataloader)
    print(f"  Restoring remaining state...")
    training_state = checkpoint["training_state"]

    # Restore RNG state
    if "rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["rng_state"]["torch"])
        if checkpoint["rng_state"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["rng_state"]["cuda"])
        np.random.set_state(checkpoint["rng_state"]["numpy"])
        random.setstate(checkpoint["rng_state"]["python"])

    # Restore dataloader state
    if "dataloader" in checkpoint and checkpoint["dataloader"]["sampler_epoch"] is not None:
        if hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(checkpoint["dataloader"]["sampler_epoch"])

    print(f"  DEBUG: Final model weight sum: {ddp_model.module.layers[0].weight.data.sum().item():.2f}")

    # Stop checkpoint server and cancel the background task
    await server.stop()
    server_task.cancel()
    try:
        await server_task
    except asyncio.CancelledError:
        pass

    # Continue training
    print(f"\n[5/5] Continuing training...")
    training_loop(
        ddp_model=ddp_model,
        optimizer=optimizer,
        dataloader=dataloader,
        args=args,
        device=device,
        rank=new_rank,
        world_size=args.world_size,
        start_step=training_state.get("step", 0),
        start_epoch=training_state.get("epoch", 0),
        start_batch_idx=training_state.get("batch_idx", 0),
        signal_coordinator=None,
        handle_migration=False,
    )

    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="DDP Live Migration - 4 Worker")
    parser.add_argument("--mode", choices=["train", "join"], required=True)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--master-addr", type=str, required=True)
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--checkpoint-port", type=int, default=13337)
    parser.add_argument("--rendezvous-host", type=str, required=True)
    parser.add_argument("--rendezvous-port", type=int, default=29501)
    parser.add_argument("--new-master-addr", type=str, required=True)
    parser.add_argument("--new-master-port", type=int, default=29502)

    args = parser.parse_args()

    if args.mode == "train":
        train_mode(args)
    else:
        asyncio.run(join_mode(args))


# Global storage for checkpoint (staying workers)
_saved_checkpoint = None


if __name__ == "__main__":
    main()
