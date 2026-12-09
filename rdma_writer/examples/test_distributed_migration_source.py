#!/usr/bin/env python3
"""
Distributed migration source test.

This script tests multi-rank checkpoint saving with DataLoader state preservation.

Each rank:
1. Trains with its portion of data (DistributedSampler)
2. Saves its local state
3. Rank 0 aggregates and sends checkpoint via RDMA

Usage:
    # Using torchrun (recommended)
    torchrun --nproc_per_node=2 examples/test_distributed_migration_source.py <destination_host> --port 13337

    # Or using torch.distributed.launch
    python -m torch.distributed.launch --nproc_per_node=2 examples/test_distributed_migration_source.py <destination_host> --port 13337
"""

import argparse
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.utils.data import DistributedSampler

from torchdata.stateful_dataloader import StatefulDataLoader
from rdma_checkpoint import RDMACheckpointWriter
from test_utils import compute_state_dict_checksums, save_verification_file
from data_utils import DummyDataset
from distributed_utils import (
    setup_distributed,
    cleanup_distributed,
    is_main_rank,
    barrier,
    print_rank,
    all_gather_objects,
)


class SimpleModel(nn.Module):
    """Simple model for distributed testing."""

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


def test_distributed_source(args):
    """Run distributed migration source test."""
    # Setup distributed environment
    rank, local_rank, world_size, device = setup_distributed(
        backend="nccl" if torch.cuda.is_available() else "gloo"
    )

    try:
        if is_main_rank():
            print("=" * 70)
            print("DISTRIBUTED MIGRATION SOURCE TEST")
            print("=" * 70)
            print(f"World size: {world_size}")
            print(f"Device: {device}")

        # Set seed for reproducibility (same across all ranks)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

        # Initialize model on each rank
        print_rank(f"Initializing model (seed={args.seed})...")
        model = SimpleModel(hidden_size=args.hidden_size).to(device)

        # Wrap model with DDP for distributed training
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        if is_main_rank():
            param_count = sum(p.numel() for p in model.parameters())
            param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            print(f"\n[1/5] Model initialized")
            print(f"  Parameters: {param_count:,} ({param_bytes / 1e6:.2f} MB)")

        # Create dataset with DistributedSampler
        print_rank("Creating distributed dataloader...")
        dataset = DummyDataset(size=1000, feature_dim=args.hidden_size)

        # Use DistributedSampler for data parallelism
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.seed,
        )

        # StatefulDataLoader with DistributedSampler
        dataloader = StatefulDataLoader(
            dataset,
            batch_size=32,
            sampler=sampler,
            num_workers=2,
            snapshot_every_n_steps=1,
        )

        if is_main_rank():
            print(f"  ✓ DataLoader created")
            print(f"    Total samples: {len(dataset)}")
            print(f"    Samples per rank: {len(sampler)}")
            print(f"    Batch size: 32")

        # Training state trackers
        epoch = 0
        global_step = 0
        samples_processed = 0

        # Train model
        if is_main_rank():
            print(f"\n[2/5] Training for {args.training_steps} steps...")

        barrier()
        dataloader_iter = iter(dataloader)

        for step in range(args.training_steps):
            try:
                x, y = next(dataloader_iter)
                x = x.to(device)

                # Forward pass
                output = model(x)
                loss = output.mean()

                # Backward pass
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                global_step += 1
                samples_processed += x.size(0)

                # Log from rank 0 only
                if is_main_rank() and (step % 5 == 0 or step == args.training_steps - 1):
                    print(
                        f"  Step {global_step}: loss = {loss.item():.6f}, "
                        f"samples = {samples_processed} (rank 0)"
                    )

            except StopIteration:
                # End of epoch
                epoch += 1
                sampler.set_epoch(epoch)
                dataloader_iter = iter(dataloader)
                if is_main_rank():
                    print(f"  Epoch {epoch} complete")

        barrier()

        # Gather training state from all ranks
        local_training_state = {
            "rank": rank,
            "epoch": epoch,
            "global_step": global_step,
            "samples_processed": samples_processed,
        }

        all_training_states = all_gather_objects(local_training_state)

        if is_main_rank():
            print(f"\n[3/5] Training complete")
            print("  Training state per rank:")
            for ts in all_training_states:
                print(
                    f"    Rank {ts['rank']}: epoch={ts['epoch']}, "
                    f"step={ts['global_step']}, samples={ts['samples_processed']}"
                )

        # Prepare state dict (rank 0 saves full model state)
        if is_main_rank():
            print(f"\n[4/5] Preparing checkpoint...")

            # For DDP, we save the underlying module's state
            state_dict = {
                "model": model.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "dataloader": dataloader.state_dict(),
                "training_state": {
                    "epoch": epoch,
                    "global_step": global_step,
                    "samples_processed": samples_processed,
                    "world_size": world_size,
                    "all_ranks_state": all_training_states,
                },
                "rng_state": {
                    "torch": torch.get_rng_state(),
                    "cuda": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    ),
                    "numpy": np.random.get_state(),
                    "python": random.getstate(),
                },
                "distributed": {
                    "world_size": world_size,
                    "backend": dist.get_backend(),
                },
            }

            # Compute checksums
            print(f"  Computing checksums...")
            start = time.time()
            checksums = compute_state_dict_checksums(state_dict)
            checksum_time = (time.time() - start) * 1000
            print(f"  ✓ Computed {len(checksums)} checksums in {checksum_time:.1f}ms")

            # Send checkpoint via RDMA
            print(
                f"\n[5/5] Sending checkpoint to {args.destination_host}:{args.port}..."
            )
            start = time.time()

            writer = RDMACheckpointWriter(
                remote_host=args.destination_host,
                remote_port=args.port,
            )
            dcp.save(state_dict, storage_writer=writer)
            checkpoint_id = writer.checkpoint_id

            transfer_time = (time.time() - start) * 1000
            print(f"  ✓ Checkpoint sent in {transfer_time:.1f}ms")
            print(f"  Checkpoint ID: {checkpoint_id}")

            # Save verification file
            print(f"  Saving verification file...")
            import json

            with open(args.verification_file, "w") as f:
                json_data = {
                    "checksums": checksums,
                    "checkpoint_id": checkpoint_id,
                    "training_state": {
                        "epoch": state_dict["training_state"]["epoch"],
                        "global_step": state_dict["training_state"]["global_step"],
                        "samples_processed": state_dict["training_state"][
                            "samples_processed"
                        ],
                        "world_size": world_size,
                    },
                }
                json.dump(json_data, f, indent=2)
            print(f"  ✓ Verification file saved: {args.verification_file}")

            # Summary
            print("\n" + "=" * 70)
            print("DISTRIBUTED SOURCE TEST COMPLETE")
            print("=" * 70)
            print(f"Checkpoint ID: {checkpoint_id}")
            print(f"Transfer time: {transfer_time:.1f}ms")
            print(f"World size: {world_size}")
            print(f"Verification file: {args.verification_file}")
            print("\nNext: Run test_distributed_migration_destination.py to verify loading")

        # Synchronize all ranks before exit
        barrier()

    finally:
        cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description="Distributed Migration Source Test")
    parser.add_argument("destination_host", help="Destination host IP/hostname")
    parser.add_argument("--port", type=int, default=13337, help="Destination port")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Model hidden size")
    parser.add_argument("--training-steps", type=int, default=10, help="Training steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--verification-file",
        default="checkpoint_verification_distributed.json",
        help="Path to save verification data",
    )

    args = parser.parse_args()
    test_distributed_source(args)


if __name__ == "__main__":
    main()
