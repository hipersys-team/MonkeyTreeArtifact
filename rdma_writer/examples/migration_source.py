#!/usr/bin/env python3
"""
Source node for GPU migration test.

This node:
1. Trains model to some state
2. Sends checkpoint to destination node via RDMA
3. Can shut down after successful migration

Usage:
    # First start destination node:
    # python examples/migration_destination.py --port 13337

    # Then run source (from another terminal or machine):
    python examples/migration_source.py <destination_host> --port 13337 --device cuda

The checkpoint will be sent over RDMA network to the destination, where it
will be loaded locally without disk I/O for fast migration.
"""

import argparse
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.distributed.checkpoint as dcp

from torchdata.stateful_dataloader import StatefulDataLoader
from rdma_checkpoint import RDMACheckpointWriter
from data_utils import DummyDataset


class SimpleModel(nn.Module):
    """A simple model for testing migration."""

    def __init__(self, hidden_size: int = 1024):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.ReLU(),
            nn.Linear(hidden_size * 4, hidden_size * 4),
            nn.ReLU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )

    def forward(self, x):
        return self.layers(x)


def migration_source(args):
    """
    Source node that trains and sends checkpoint to destination via RDMA.

    This simulates the migration source where:
    - Train model to some state
    - Trigger migration by sending checkpoint via RDMA
    - Destination receives checkpoint and continues training
    - Source can shut down after migration
    """
    # Initialize and train model
    print(f"Initializing model (hidden_size={args.hidden_size}) on {args.device}")
    model = SimpleModel(hidden_size=args.hidden_size).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"Model size: {param_bytes / 1e6:.2f} MB\n")

    # Create dataloader with stateful checkpointing
    print("Creating StatefulDataLoader...")
    dataset = DummyDataset(size=1000, feature_dim=args.hidden_size)
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        snapshot_every_n_steps=1,  # Capture state at every step
    )
    print(f"✓ DataLoader created: {len(dataset)} samples, batch_size=32\n")

    # Training state trackers
    epoch = 0
    global_step = 0
    samples_processed = 0

    # Train model on source node
    print("=" * 60)
    print("TRAINING ON SOURCE NODE")
    print("=" * 60)
    dataloader_iter = iter(dataloader)

    for step in range(args.training_steps):
        try:
            x, y = next(dataloader_iter)
            x = x.to(args.device)

            loss = model(x).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            global_step += 1
            samples_processed += x.size(0)

            print(f"Step {global_step}: loss = {loss.item():.6f}, samples = {samples_processed}")
        except StopIteration:
            # End of epoch
            epoch += 1
            dataloader_iter = iter(dataloader)
            print(f"Epoch {epoch} complete")

    print(f"\n✓ Training complete ({global_step} steps, {samples_processed} samples)\n")

    # Trigger migration: send checkpoint to destination via RDMA
    print("=" * 60)
    print(f"MIGRATING TO {args.destination_host}:{args.port}")
    print("=" * 60)
    print("Sending checkpoint via RDMA...")

    # Generate checkpoint ID first (before creating writer)
    checkpoint_id = f"ckpt_{int(time.time() * 1000)}"

    # Capture complete training state including dataloader position and RNG states
    state_dict = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "dataloader": dataloader.state_dict(),
        "training_state": {
            "epoch": epoch,
            "global_step": global_step,
            "samples_processed": samples_processed,
        },
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
        "_checkpoint_metadata": {
            "checkpoint_id": checkpoint_id,
            "timestamp": time.time(),
            "source": "migration_source",
        },
    }

    start = time.time()

    # RDMACheckpointWriter: send checkpoint over RDMA network (pyverbs)
    writer = RDMACheckpointWriter(
        remote_host=args.destination_host,
        remote_port=args.port,
        checkpoint_id=checkpoint_id,  # Pass explicit checkpoint ID
    )
    dcp.save(state_dict, storage_writer=writer)

    transfer_time = (time.time() - start) * 1000
    print(f"✓ Checkpoint sent in {transfer_time:.1f}ms")
    print(f"  Checkpoint ID: {checkpoint_id}")
    print(f"  Size: {param_bytes / 1e6:.2f} MB\n")

    print("=" * 60)
    print("MIGRATION COMPLETE")
    print("=" * 60)
    print("Checkpoint has been sent to destination node.")
    print("Destination will load it locally and continue training.")
    print("Source node can now shut down.")


def main():
    parser = argparse.ArgumentParser(description="Migration Source Node")
    parser.add_argument("destination_host", help="Destination host IP/hostname")
    parser.add_argument("--port", type=int, default=13337, help="Destination port")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Model hidden size")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--training-steps", type=int, default=10,
                       help="Number of training steps before migration")

    args = parser.parse_args()

    # Validate destination host
    if not args.destination_host:
        parser.error("destination_host is required")

    # Run migration source
    migration_source(args)


if __name__ == "__main__":
    main()
