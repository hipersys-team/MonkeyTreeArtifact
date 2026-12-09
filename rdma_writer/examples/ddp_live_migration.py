#!/usr/bin/env python3
"""
DDP Live Migration Example (Simplified Checkpoint-Based Approach)

Demonstrates live worker migration with DDP where:
- A and B train together
- Migration triggered: Both A and B checkpoint their full state
  - A sends full model checkpoint to C via RDMA
  - B saves checkpoint to local memory
- Both A and B destroy process group
- A exits
- B reloads from memory checkpoint and re-inits with C
- C loads checkpoint from RDMA and joins B
- B and C continue training together

This simplified approach properly preserves ALL training state:
- Model parameters (full model - DDP doesn't shard)
- Optimizer state (momentum, Adam states, etc.)
- Dataloader state (sampler epoch)
- RNG state (torch, cuda, numpy, python)
- Training progress (step, epoch, batch_idx)

For production use, you would need:
- Proper orchestration to handle environment variables
- Error handling and recovery
- Monitoring and logging
- Integration with your training framework

Usage:

    # Step 1: Start A + B training (normal DDP training)
    # Server A:
    torchrun --nnodes=2 --nproc_per_node=1 \
        --rdzv_id=ddp_job --rdzv_backend=c10d --rdzv_endpoint=A_IP:29500 \
        examples/ddp_live_migration.py --mode train \
        --rendezvous-host B_IP --rendezvous-port 29501

    # Server B:
    torchrun --nnodes=2 --nproc_per_node=1 \
        --rdzv_id=ddp_job --rdzv_backend=c10d --rdzv_endpoint=A_IP:29500 \
        examples/ddp_live_migration.py --mode train \
        --rendezvous-host B_IP --rendezvous-port 29501

    # Step 2: Start C as replacement worker (waits idle for checkpoint)
    # Server C:
    python examples/ddp_live_migration.py --mode join \
        --checkpoint-port 13337 \
        --rendezvous-host B_IP --rendezvous-port 29501

    # Step 3: Trigger migration on A
    ./tests/trigger_migration.sh <A_PID> <C_IP> 13337

    # After trigger:
    # - A checkpoints full model to C via RDMA and exits
    # - B checkpoints to memory
    # - Both destroy process group
    # - B reloads checkpoint, re-inits with C
    # - C loads checkpoint, joins B
    # - B + C continue training together

Note: This example requires GPUs and proper RDMA setup.
"""

import argparse
import asyncio
import os
import sys
import time
from typing import Optional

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
    SimpleMigrationCoordinator,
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
    start_step: int = 0,
    start_epoch: int = 0,
    start_batch_idx: int = 0,
    signal_coordinator: Optional[ElasticMigrationCoordinator] = None,
    migration_coordinator: Optional[SimpleMigrationCoordinator] = None,
):
    """
    Shared training loop for both train_mode and join_mode.

    Args:
        ddp_model: DDP-wrapped model
        optimizer: Optimizer
        dataloader: Training dataloader
        args: Command line arguments
        device: Device to use
        start_step: Starting step number (for resumed training)
        start_epoch: Starting epoch number (for resumed training)
        start_batch_idx: Starting batch index (for resumed training)
        signal_coordinator: Optional signal coordinator for migration (train mode only)
        migration_coordinator: Optional migration coordinator (train mode only)

    Returns:
        Final (step, epoch) tuple
    """
    step = start_step
    epoch = start_epoch

    # Get rank for logging
    rank = dist.get_rank() if dist.is_initialized() else 0

    print(f"\n[Rank {rank}] Starting training from step={step}, epoch={epoch}, batch_idx={start_batch_idx}...")

    for epoch in range(start_epoch, args.epochs):
        # Set sampler epoch for shuffling
        if isinstance(dataloader.sampler, DistributedSampler):
            dataloader.sampler.set_epoch(epoch)

        for batch_idx, (x, y) in enumerate(dataloader):
            # Skip batches we've already processed (for resumed training)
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

            # Check for migration signal (only if coordinator provided)
            if signal_coordinator and migration_coordinator:
                # Check local signal (any rank can receive SIGUSR1)
                local_migration = signal_coordinator.check_migration_triggered()

                # Gather migration status from ALL ranks
                # This allows ANY rank to trigger migration for everyone
                my_migration_info = [None]
                if local_migration:
                    my_migration_info = [{
                        "destination_host": local_migration.destination_host,
                        "destination_port": local_migration.destination_port,
                        "triggered_by_rank": rank,
                    }]

                # All-gather: each rank shares its status, all ranks see all statuses
                all_migration_info = [None] * dist.get_world_size()
                dist.all_gather_object(all_migration_info, my_migration_info[0])

                # Check if ANY rank triggered migration
                migration_info = [None]
                for info in all_migration_info:
                    if info is not None:
                        migration_info = [info]
                        break

                if migration_info[0] is not None:
                    dest_host = migration_info[0]["destination_host"]
                    dest_port = migration_info[0]["destination_port"]
                    triggered_by = migration_info[0].get("triggered_by_rank", 0)
                    print(f"\n[Rank {rank}] Migration triggered by rank {triggered_by}!")
                    print(f"  Destination: {dest_host}:{dest_port}")

                    # Determine if this worker is migrating or staying
                    # For this example, we assume rank 0 migrates
                    is_migrating = (rank == 0)

                    if is_migrating:
                        print(f"  [Rank {rank}] I am migrating -> creating checkpoint and sending to C")
                    else:
                        print(f"  [Rank {rank}] I am staying -> creating checkpoint to memory")

                    # Create full checkpoint with ALL state
                    # DDP: No need for SHARDED_STATE_DICT (each rank has full model)
                    checkpoint = create_full_checkpoint(
                        model=ddp_model,  # Can pass DDP model directly
                        optimizer=optimizer,
                        dataloader=dataloader,
                        step=step,
                        epoch=epoch,
                        batch_idx=batch_idx,
                    )

                    # Checkpoint (A sends to C, B saves to memory)
                    migration_coordinator.checkpoint_and_migrate(
                        state_dict=checkpoint,
                        dest_host=dest_host,
                        dest_port=dest_port,
                        is_migrating=is_migrating,
                    )

                    # Barrier and destroy process group
                    migration_coordinator.barrier_and_destroy()

                    if is_migrating:
                        print(f"  [Rank {rank}] Checkpoint sent, exiting...")
                        sys.exit(0)

                    # B continues: reload and re-init
                    print(f"  [Rank {rank}] Reloading checkpoint from memory...")
                    checkpoint = migration_coordinator.reload_from_memory()

                    # Wait for C to be ready
                    # Note: Use dest_host (C's IP) for the barrier since C is the master
                    print(f"  [Rank {rank}] Waiting for new worker (C) to be ready...")
                    print(f"    Connecting to barrier at {dest_host}:{args.rendezvous_port}")
                    barrier = ExternalBarrier(
                        host=dest_host,  # C's IP - where the barrier master is
                        port=args.rendezvous_port,
                        world_size=2,
                        rank=0,  # B becomes rank 0
                        is_master=False,
                    )
                    barrier.wait_for_all("new_worker_ready", timeout=120.0)

                    # Re-init process group with C
                    # Use new_nccl_init_method which should point to B (the new master)
                    print(f"  [Rank {rank}] Reinitializing process group with C...")
                    print(f"    init_method: {args.new_nccl_init_method}")
                    dist.init_process_group(
                        backend="nccl",
                        init_method=args.new_nccl_init_method,
                        world_size=2,
                        rank=0,
                    )

                    # Create new model and optimizer for new process group
                    print(f"  [Rank {rank}] Creating fresh model and wrapping with DDP...")
                    model = SimpleModel(args.hidden_size).to(device)
                    ddp_model = DDP(model)
                    optimizer = torch.optim.Adam(ddp_model.parameters(), lr=0.001)

                    # Create fresh dataloader with correct rank (B is now rank 0)
                    dataset = DummyDataset(size=1000, hidden_size=args.hidden_size)
                    sampler = DistributedSampler(dataset, num_replicas=2, rank=0, shuffle=True)
                    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

                    # Restore all state from checkpoint
                    print(f"  [Rank {rank}] Restoring all state from checkpoint...")
                    training_state = restore_from_checkpoint(
                        state_dict=checkpoint,
                        model=ddp_model,
                        optimizer=optimizer,
                        dataloader=dataloader,
                    )

                    # B continues training with fresh training_loop call
                    # (Can't reuse current loop since for-loop state is already set)
                    rank = 0  # Update rank after reform
                    print(f"  [Rank {rank}] Process group reformed, resuming training...")

                    # Call training_loop fresh with restored state (no migration handling)
                    return training_loop(
                        ddp_model,
                        optimizer,
                        dataloader,
                        args,
                        device,
                        start_step=training_state["step"],
                        start_epoch=training_state["epoch"],
                        start_batch_idx=training_state["batch_idx"],
                        signal_coordinator=None,  # No more migration after reform
                        migration_coordinator=None,
                    )

            time.sleep(0.05)  # Slow down for demonstration

    print(f"\n[Rank {rank}] Training complete")
    return step, epoch


def train_mode(args):
    """
    Normal training mode: A and B train together with DDP.

    When migration is triggered (via SIGUSR1):
    - Both A and B checkpoint their full state
    - A sends checkpoint to C via RDMA
    - B saves checkpoint to local memory
    - Both destroy process group
    - A exits
    - B reloads checkpoint, re-inits with C, continues training
    """
    # Setup distributed
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    dist.init_process_group(backend="nccl")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    print(f"=== Rank {rank}/{world_size} Training Mode (DDP) ===")
    print(f"  PID: {os.getpid()}")
    print(f"  Device: {device}")

    # Initialize model and wrap with DDP
    model = SimpleModel(args.hidden_size).to(device)
    ddp_model = DDP(model)

    optimizer = torch.optim.Adam(ddp_model.parameters(), lr=0.001)

    # Create dataloader with DistributedSampler
    dataset = DummyDataset(size=1000, hidden_size=args.hidden_size)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    # Install migration signal handler (SIGUSR1)
    signal_coordinator = ElasticMigrationCoordinator(rank=rank, world_size=world_size)
    signal_coordinator.install_signal_handler()

    print(f"  ✓ Migration signal handler installed")
    print(f"  To trigger migration, run:")
    print(f"    ./tests/trigger_migration.sh {os.getpid()} <DEST_HOST> <DEST_PORT>")

    # Initialize simplified migration coordinator
    migration_coordinator = SimpleMigrationCoordinator(
        rank=rank,
        world_size=world_size,
        rendezvous_host=args.rendezvous_host,
        rendezvous_port=args.rendezvous_port,
    )

    # Enter training loop
    training_loop(
        ddp_model,
        optimizer,
        dataloader,
        args,
        device,
        start_step=0,
        start_epoch=0,
        start_batch_idx=0,
        signal_coordinator=signal_coordinator,
        migration_coordinator=migration_coordinator,
    )

    if dist.is_initialized():
        dist.destroy_process_group()


async def join_mode(args):
    """
    Join mode: New worker (C) loads checkpoint and joins existing worker (B),
    then continues training.

    C receives full model checkpoint via RDMA, restores ALL state, and joins B.
    """
    print(f"=== New Worker Join Mode (DDP) ===")
    print(f"  Checkpoint port: {args.checkpoint_port}")
    print(f"  Rendezvous: {args.rendezvous_host}:{args.rendezvous_port}")

    # Start local checkpoint server to receive checkpoint
    print(f"\n[1/5] Starting checkpoint server on port {args.checkpoint_port}...")
    server = CheckpointServer(host="0.0.0.0", port=args.checkpoint_port)
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(1.0)

    print(f"  ✓ Server listening on 0.0.0.0:{args.checkpoint_port}")
    print(f"  Waiting for checkpoint from migrating worker...")

    # Wait for checkpoint to arrive
    timeout = 300.0  # 5 minutes
    start_time = time.time()

    while len(server._checkpoints) == 0:
        if time.time() - start_time > timeout:
            raise TimeoutError("Timeout waiting for checkpoint")
        await asyncio.sleep(0.5)

    checkpoint_id = list(server._checkpoints.keys())[0]
    print(f"  ✓ Received checkpoint: {checkpoint_id}")

    # Initialize device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    print(f"\n[2/5] Loading checkpoint...")

    # Load checkpoint from local server
    from torch.distributed import checkpoint as dcp
    from src.rdma_checkpoint.local_reader import LocalCheckpointReader

    reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)

    # Create model and optimizer (will be overwritten by checkpoint)
    model = SimpleModel(args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # IMPORTANT: Step optimizer once to populate state structure
    # DCP needs matching structure to know where to put loaded values
    # Without this, optimizer.state_dict()['state'] is empty
    dummy_input = torch.randn(1, args.hidden_size, device=device)
    dummy_output = model(dummy_input)
    dummy_loss = dummy_output.sum()
    dummy_loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # Load checkpoint (no SHARDED_STATE_DICT for DDP)
    # Initialize checkpoint structure to match what was saved
    import numpy as np
    import random
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "training_state": {
            "step": 0,
            "epoch": 0,
            "batch_idx": 0,
        },
        "dataloader": {
            "sampler_epoch": None,
        },
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    dcp.load(checkpoint, storage_reader=reader)

    print(f"  ✓ Checkpoint loaded: step={checkpoint['training_state'].get('step', 0)}, "
          f"epoch={checkpoint['training_state'].get('epoch', 0)}")

    # Signal ready to B
    print(f"\n[3/5] Signaling ready to waiting worker (B)...")
    barrier = ExternalBarrier(
        host=args.rendezvous_host,
        port=args.rendezvous_port,
        world_size=2,
        rank=1,
        is_master=True,
    )
    barrier.signal_ready("new_worker_ready")
    print(f"  ✓ Signaled ready")

    # Init process group with B
    print(f"\n[4/5] Initializing process group with B...")
    dist.init_process_group(
        backend="nccl",
        init_method=args.nccl_init_method,
        world_size=2,
        rank=1,
    )
    print(f"  ✓ Process group initialized as rank 1")

    # Wrap model with DDP
    ddp_model = DDP(model)

    # Create dataloader
    dataset = DummyDataset(size=1000, hidden_size=args.hidden_size)
    sampler = DistributedSampler(dataset, num_replicas=2, rank=1, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    # Restore all state from checkpoint
    print(f"  Restoring all state from checkpoint...")
    training_state = restore_from_checkpoint(
        state_dict=checkpoint,
        model=ddp_model,
        optimizer=optimizer,
        dataloader=dataloader,
    )

    # Stop checkpoint server before entering training loop
    await server.stop()

    # Continue training with reformed process group
    print(f"\n[5/5] Continuing training with reformed process group...")
    training_loop(
        ddp_model,
        optimizer,
        dataloader,
        args,
        device,
        start_step=training_state.get("step", 0),
        start_epoch=training_state.get("epoch", 0),
        start_batch_idx=training_state.get("batch_idx", 0),
        signal_coordinator=None,  # No signal handling in join mode
        migration_coordinator=None,
    )

    dist.destroy_process_group()
    print(f"\n=== Join Mode Complete ===")


def main():
    parser = argparse.ArgumentParser(description="DDP Live Migration Example")
    parser.add_argument(
        "--mode",
        choices=["train", "join"],
        required=True,
        help="Mode: 'train' for normal training (A+B), 'join' for new worker (C)"
    )
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--checkpoint-port", type=int, default=13337,
                        help="Port for checkpoint server (join mode)")
    parser.add_argument("--rendezvous-host", type=str, default="localhost",
                        help="TCPStore host for migration coordination")
    parser.add_argument("--rendezvous-port", type=int, default=29501,
                        help="TCPStore port for migration coordination")
    parser.add_argument("--nccl-init-method", type=str, default=None,
                        help="NCCL init method (e.g., tcp://host:port). If not set, uses rendezvous_host:rendezvous_port+100")
    parser.add_argument("--new-nccl-init-method", type=str, default=None,
                        help="NCCL init method for AFTER migration (e.g., tcp://new_master:port). "
                             "Used by B when reforming with C. If not set, uses nccl_init_method.")

    args = parser.parse_args()

    # Set default NCCL init method if not provided
    if args.nccl_init_method is None:
        args.nccl_init_method = f"tcp://{args.rendezvous_host}:{args.rendezvous_port + 100}"

    # Default new init method to same as original (works for localhost testing)
    if args.new_nccl_init_method is None:
        args.new_nccl_init_method = args.nccl_init_method

    if args.mode == "train":
        train_mode(args)
    else:  # join
        asyncio.run(join_mode(args))


if __name__ == "__main__":
    main()
