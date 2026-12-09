#!/usr/bin/env python3
"""
Test script for migration source node.

This script:
1. Initializes model with fixed seed
2. Trains for specified steps
3. Computes checksums of all parameters
4. Saves verification file
5. Sends checkpoint via RDMA
6. Provides clear output for testing

Usage:
    python examples/test_migration_source.py <destination_host> --port 13337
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
from test_utils import compute_state_dict_checksums, save_verification_file
from data_utils import DummyDataset


class SimpleModel(nn.Module):
    """Simple model for testing."""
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


def test_source(args):
    """Run migration source test."""
    print("=" * 70)
    print("MIGRATION SOURCE TEST")
    print("=" * 70)

    # Set seed for reproducibility (destination uses same seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed(args.seed)

    # Initialize model
    print(f"\n[1/5] Initializing model (seed={args.seed})...")
    model = SimpleModel(hidden_size=args.hidden_size).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    param_count = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"  Parameters: {param_count:,} ({param_bytes / 1e6:.2f} MB)")

    # Create dataloader
    print(f"  Creating StatefulDataLoader...")
    dataset = DummyDataset(size=1000, feature_dim=args.hidden_size)
    dataloader = StatefulDataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        snapshot_every_n_steps=1,
    )
    print(f"  ✓ DataLoader created: {len(dataset)} samples")

    # Training state trackers
    epoch = 0
    global_step = 0
    samples_processed = 0

    # Train model
    print(f"\n[2/5] Training for {args.training_steps} steps...")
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

            if step % 5 == 0 or step == args.training_steps - 1:
                print(f"  Step {global_step}: loss = {loss.item():.6f}, samples = {samples_processed}")
        except StopIteration:
            epoch += 1
            dataloader_iter = iter(dataloader)

    # Generate checkpoint ID first (before creating writer)
    checkpoint_id = f"ckpt_{int(time.time() * 1000)}"

    # Prepare state dict with dataloader state and RNG states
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
            "source": "test_migration_source",
        },
    }

    # Compute checksums
    print(f"\n[3/5] Computing checksums...")
    start = time.time()
    checksums = compute_state_dict_checksums(state_dict)
    checksum_time = (time.time() - start) * 1000
    print(f"  Computed {len(checksums)} checksums in {checksum_time:.1f}ms")

    # Send checkpoint via RDMA
    print(f"\n[4/5] Sending checkpoint to {args.destination_host}:{args.port}...")
    start = time.time()

    writer = RDMACheckpointWriter(
        remote_host=args.destination_host,
        remote_port=args.port,
        checkpoint_id=checkpoint_id,  # Pass explicit checkpoint ID
    )
    dcp.save(state_dict, storage_writer=writer)

    transfer_time = (time.time() - start) * 1000
    print(f"  ✓ Checkpoint sent in {transfer_time:.1f}ms")
    print(f"  Checkpoint ID: {checkpoint_id}")

    # Save verification file with training state
    print(f"\n[5/5] Saving verification file...")
    verification_data = {
        "checksums": checksums,
        "checkpoint_id": checkpoint_id,
        "training_state": state_dict["training_state"],
    }
    import json
    with open(args.verification_file, "w") as f:
        # Convert training_state to JSON-serializable format
        json_data = {
            "checksums": checksums,
            "checkpoint_id": checkpoint_id,
            "training_state": {
                "epoch": state_dict["training_state"]["epoch"],
                "global_step": state_dict["training_state"]["global_step"],
                "samples_processed": state_dict["training_state"]["samples_processed"],
            }
        }
        json.dump(json_data, f, indent=2)
    print(f"  ✓ Verification file saved: {args.verification_file}")

    # Summary
    print("\n" + "=" * 70)
    print("SOURCE TEST COMPLETE")
    print("=" * 70)
    print(f"Checkpoint ID: {checkpoint_id}")
    print(f"Transfer time: {transfer_time:.1f}ms")
    print(f"Verification file: {args.verification_file}")
    print("\nNext: Run test_migration_destination.py to verify loading")


def main():
    parser = argparse.ArgumentParser(description="Migration Source Test")
    parser.add_argument("destination_host", help="Destination host IP/hostname")
    parser.add_argument("--port", type=int, default=13337, help="Destination port")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Model hidden size")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--training-steps", type=int, default=10, help="Training steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--verification-file", default="checkpoint_verification.json",
                       help="Path to save verification data")

    args = parser.parse_args()
    test_source(args)


if __name__ == "__main__":
    main()
