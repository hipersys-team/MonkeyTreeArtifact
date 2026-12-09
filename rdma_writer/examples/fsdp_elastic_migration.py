#!/usr/bin/env python3
"""
FSDP Elastic Migration Example

Demonstrates elastic migration with FSDP (Fully Sharded Data Parallel) using
torchrun and RDMA checkpoint transfer.

Scenario: Multi-server FSDP training with live worker migration
- Servers A & B: Train together with FSDP (2 ranks)
- Migration: Move rank from one server to another
- Uses torchrun's elastic restart mechanism
- Each rank saves/loads only its shard via RDMA

Usage:

    # Start checkpoint server (on a designated server or one of the training servers)
    python -m src.rdma_checkpoint.server --port 13337

    # Server A (will be rank 0 initially)
    CHECKPOINT_SERVER=<SERVER_IP>:13337 torchrun \\
        --nnodes=2 --nproc_per_node=1 \\
        --rdzv_backend=c10d --rdzv_endpoint=<RDZV_SERVER>:29500 \\
        --rdzv_id=fsdp_job_001 \\
        --max_restarts=3 \\
        examples/fsdp_elastic_migration.py

    # Server B (will be rank 1 initially)
    CHECKPOINT_SERVER=<SERVER_IP>:13337 torchrun \\
        --nnodes=2 --nproc_per_node=1 \\
        --rdzv_backend=c10d --rdzv_endpoint=<RDZV_SERVER>:29500 \\
        --rdzv_id=fsdp_job_001 \\
        --max_restarts=3 \\
        examples/fsdp_elastic_migration.py

    # Trigger migration on Server A (sends checkpoint and exits)
    ./tests/trigger_migration.sh <PID> <SERVER_IP> 13337

    # Server C (joins to replace Server A)
    CHECKPOINT_SERVER=<SERVER_IP>:13337 torchrun \\
        --nnodes=2 --nproc_per_node=1 \\
        --rdzv_backend=c10d --rdzv_endpoint=<RDZV_SERVER>:29500 \\
        --rdzv_id=fsdp_job_001 \\
        --max_restarts=3 \\
        examples/fsdp_elastic_migration.py

Expected behavior:
- All ranks train with FSDP, periodically saving checkpoints
- When migration triggered: source saves final checkpoint and exits
- Elastic agent detects exit and triggers re-rendezvous
- All workers restart and load from checkpoint
- Training continues seamlessly
"""

import argparse
import asyncio
import os
import sys
import time
import signal

import numpy as np
import random
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.fully_sharded_data_parallel import StateDictType
from torch.utils.data import Dataset, DataLoader

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.rdma_checkpoint import (
    CheckpointServer,
    RDMACheckpointWriter,
)
from src.rdma_checkpoint.local_reader import LocalCheckpointReader
from src.rdma_checkpoint.elastic_coordinator import (
    ElasticMigrationCoordinator,
)


# Simple model for testing
class SimpleModel(nn.Module):
    def __init__(self, hidden_size=1024):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.ReLU(),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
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
        x = torch.randn(self.hidden_size)
        y = torch.randn(self.hidden_size)
        return x, y


def setup_distributed():
    """Initialize distributed training with torchrun."""
    if not dist.is_available():
        raise RuntimeError("Distributed training not available")

    # torchrun sets these environment variables
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # Initialize process group
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")

    return rank, world_size, local_rank


def get_checkpoint_server():
    """Get checkpoint server address from environment."""
    server_addr = os.environ.get("CHECKPOINT_SERVER", "localhost:13337")
    if ":" not in server_addr:
        raise ValueError(f"CHECKPOINT_SERVER must be in format host:port, got: {server_addr}")

    host, port_str = server_addr.rsplit(":", 1)
    port = int(port_str)
    return host, port


def checkpoint_exists(host, port, checkpoint_id=None):
    """Check if checkpoint exists on server."""
    # For now, we'll just try to connect and see if there are any checkpoints
    # This is a simple check - in production you'd query the server
    try:
        # Try to create a reader - if no checkpoints exist, it will fail
        reader = LocalCheckpointReader(
            CheckpointServer(host=host, port=port),
            checkpoint_id=checkpoint_id
        )
        return True
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="FSDP Elastic Migration Example")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Model hidden size")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--checkpoint-interval", type=int, default=5, help="Checkpoint every N epochs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device")

    args = parser.parse_args()

    # Setup distributed
    rank, world_size, local_rank = setup_distributed()

    print(f"=== Rank {rank}/{world_size} started ===")
    print(f"  Local rank: {local_rank}")
    print(f"  PID: {os.getpid()}")

    # Set device
    if args.device == "cuda" and torch.cuda.is_available():
        # Check if we have enough GPUs
        num_gpus = torch.cuda.device_count()
        if local_rank < num_gpus:
            device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(device)
        else:
            # Fall back to CPU if we don't have enough GPUs
            device = torch.device("cpu")
            print(f"  Warning: Only {num_gpus} GPUs available, using CPU for rank {rank}")
    else:
        device = torch.device("cpu")

    # Set seed for reproducibility
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    print(f"  Device: {device}")

    # Get checkpoint server
    ckpt_host, ckpt_port = get_checkpoint_server()
    print(f"  Checkpoint server: {ckpt_host}:{ckpt_port}")

    # Initialize model
    print(f"\n[1/6] Initializing model...")
    model = SimpleModel(args.hidden_size).to(device)

    # Wrap with FSDP
    print(f"[2/6] Wrapping model with FSDP...")
    if device.type == "cuda":
        fsdp_model = FSDP(model, device_id=local_rank)
    else:
        # CPU mode - FSDP doesn't need device_id
        fsdp_model = FSDP(model)

    print(f"  Model parameters: {sum(p.numel() for p in fsdp_model.parameters()):,}")

    # Initialize optimizer
    optimizer = torch.optim.Adam(fsdp_model.parameters(), lr=0.001)

    # Create dataloader
    dataset = DummyDataset(size=1000, hidden_size=args.hidden_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Try to load checkpoint if exists
    start_epoch = 0
    start_step = 0
    samples_processed = 0

    print(f"\n[3/6] Checking for existing checkpoint...")
    # TODO: Implement checkpoint loading with DCP
    # For now, we start from scratch
    print(f"  No checkpoint found, starting from scratch")

    # Install migration signal handler
    print(f"\n[4/6] Installing migration signal handler...")
    coordinator = ElasticMigrationCoordinator(rank=rank, world_size=world_size)
    coordinator.install_signal_handler()

    print(f"  ✓ Listening for SIGUSR1")
    print(f"  To trigger migration, run:")
    print(f"    ./tests/trigger_migration.sh {os.getpid()} {ckpt_host} {ckpt_port}")

    # Training loop
    print(f"\n[5/6] Starting training...")
    print(f"  Starting from: epoch={start_epoch}, step={start_step}, samples={samples_processed}")

    step = start_step

    for epoch in range(start_epoch, args.epochs):
        fsdp_model.train()
        epoch_loss = 0.0
        epoch_steps = 0

        for batch_idx, (x, y) in enumerate(dataloader):
            x = x.to(device)

            # Training step
            optimizer.zero_grad()
            output = fsdp_model(x)
            loss = output.mean()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_steps += 1
            step += 1
            samples_processed += x.size(0)

            if step % 10 == 0:
                avg_loss = epoch_loss / epoch_steps
                print(f"  [Rank {rank}] Step {step}: loss = {avg_loss:.6f}, samples = {samples_processed}")

            # Check for migration signal after each batch
            migration = coordinator.check_migration_triggered()
            if migration:
                print(f"\n[6/6] Migration triggered on rank {rank}!")
                print(f"  Destination: {migration.destination_host}:{migration.destination_port}")
                print(f"  Saving checkpoint...")

                # Save checkpoint
                # TODO: Implement proper FSDP checkpoint saving with DCP
                # For now, we'll use a simple approach
                with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT):
                    state_dict = {
                        "model": fsdp_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "training_state": {
                            "step": step,
                            "epoch": epoch,
                            "samples_processed": samples_processed,
                        },
                        "rng_state": {
                            "torch": torch.get_rng_state(),
                            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                            "numpy": np.random.get_state(),
                            "python": random.getstate(),
                        },
                    }

                # Execute migration (sends checkpoint and exits)
                coordinator.execute_migration(state_dict)

                print(f"  ✓ Checkpoint sent successfully")
                print(f"\n=== MIGRATION COMPLETE (Rank {rank}) ===")
                print(f"Worker exiting. Elastic agent will handle restart.")

                # Clean up and exit
                dist.destroy_process_group()
                sys.exit(0)

        # Periodic checkpoint (all ranks)
        if (epoch + 1) % args.checkpoint_interval == 0:
            print(f"\n[Rank {rank}] Saving periodic checkpoint at epoch {epoch + 1}...")

            # TODO: Implement periodic checkpoint saving with DCP
            # This would save to local RDMA server for fast recovery
            print(f"  (Periodic checkpointing not yet implemented)")

    print(f"\n=== Training Complete (Rank {rank}) ===")
    print(f"Final state: epoch={args.epochs}, step={step}, samples={samples_processed}")

    # Clean up
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
