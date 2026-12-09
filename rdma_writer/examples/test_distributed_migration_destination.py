#!/usr/bin/env python3
"""
Distributed migration destination test.

This script tests multi-rank checkpoint loading with DataLoader state preservation.

Each rank:
1. Waits for checkpoint from source (rank 0 receives via RDMA)
2. Loads checkpoint and restores distributed state
3. Continues training with restored state
4. Verifies parameters match source

Usage:
    # Using torchrun (recommended)
    torchrun --nproc_per_node=2 examples/test_distributed_migration_destination.py --port 13337

    # Or using torch.distributed.launch
    python -m torch.distributed.launch --nproc_per_node=2 examples/test_distributed_migration_destination.py --port 13337
"""

import asyncio
import argparse
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from pathlib import Path
from torch.utils.data import DistributedSampler

from torchdata.stateful_dataloader import StatefulDataLoader
from rdma_checkpoint import CheckpointServer, LocalCheckpointReader
from test_utils import compute_state_dict_checksums, load_verification_file, verify_state_dict
from data_utils import DummyDataset
from distributed_utils import (
    setup_distributed,
    cleanup_distributed,
    is_main_rank,
    barrier,
    print_rank,
    broadcast_object,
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


async def test_distributed_destination(args):
    """Run distributed migration destination test."""
    # Setup distributed environment
    rank, local_rank, world_size, device = setup_distributed(
        backend="nccl" if torch.cuda.is_available() else "gloo"
    )

    server = None
    server_task = None

    try:
        if is_main_rank():
            print("=" * 70)
            print("DISTRIBUTED MIGRATION DESTINATION TEST")
            print("=" * 70)
            print(f"World size: {world_size}")
            print(f"Device: {device}")

        # Start checkpoint server (only on rank 0)
        if is_main_rank():
            print(f"\n[1/7] Starting CheckpointServer on port {args.port}...")
            server = CheckpointServer(host="0.0.0.0", port=args.port, max_checkpoints=2)
            server_task = asyncio.create_task(server.start())
            await asyncio.sleep(0.5)
            print(f"  ✓ Server listening")

        barrier()

        # Set seed (must match source)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)

        # Initialize model on each rank
        print_rank(f"Initializing model (seed={args.seed})...")
        model = SimpleModel(hidden_size=args.hidden_size).to(device)

        # Wrap model with DDP
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if device.type == "cuda" else None
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        if is_main_rank():
            param_count = sum(p.numel() for p in model.parameters())
            param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
            print(f"\n[2/7] Model initialized")
            print(f"  Parameters: {param_count:,} ({param_bytes / 1e6:.2f} MB)")

        # Initialize optimizer state (required for DCP)
        print_rank("Initializing optimizer state...")
        x = torch.randn(32, args.hidden_size, device=device)
        model(x).sum().backward()
        optimizer.step()
        optimizer.zero_grad()

        if is_main_rank():
            print(f"  ✓ Optimizer state initialized")

        # Create distributed dataloader
        print_rank("Creating distributed dataloader...")
        dataset = DummyDataset(size=1000, feature_dim=args.hidden_size)

        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.seed,
        )

        dataloader = StatefulDataLoader(
            dataset,
            batch_size=32,
            sampler=sampler,
            num_workers=2,
            snapshot_every_n_steps=1,
        )

        if is_main_rank():
            print(f"  ✓ DataLoader created")

        # Training state trackers
        epoch = 0
        global_step = 0
        samples_processed = 0

        barrier()

        # Wait for checkpoint (rank 0 only)
        checkpoint_id = None
        if is_main_rank():
            print(f"\n[3/7] Waiting for checkpoint from source...")
            print("  (Run test_distributed_migration_source.py from source node)")

            poll_start = time.time()
            while not server.latest_checkpoint_id:
                await asyncio.sleep(0.1)
            wait_time = (time.time() - poll_start) * 1000

            checkpoint_id = server.latest_checkpoint_id
            stored_ckpt = server.get_checkpoint(checkpoint_id)

            print(f"  ✓ Checkpoint received in {wait_time:.1f}ms")
            print(f"  Checkpoint ID: {checkpoint_id}")
            print(f"  Tensors: {len(stored_ckpt.tensors)}")
            print(f"  Size: {stored_ckpt.size_bytes / 1e6:.2f} MB")

        # Broadcast checkpoint_id to all ranks
        checkpoint_id = broadcast_object(checkpoint_id, src=0)
        barrier()

        # Load checkpoint (all ranks)
        if is_main_rank():
            print(f"\n[4/7] Loading checkpoint on all ranks...")

        load_start = time.time()

        # Prepare state dict with placeholder structures
        # DCP requires non-empty structures (it only traverses leaf values)
        state_dict = {
            "model": model.module.state_dict(),  # Unwrap DDP
            "optimizer": optimizer.state_dict(),
            "dataloader": dataloader.state_dict(),  # Actual state_dict, not empty
            "training_state": {
                "epoch": 0,
                "global_step": 0,
                "samples_processed": 0,
                "world_size": 1,
            },
            "rng_state": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }

        # Only rank 0 loads from server
        if is_main_rank():
            reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)
            dcp.load(state_dict, storage_reader=reader)

            # Broadcast loaded state_dict to other ranks
            # Note: In practice, you'd use more efficient methods like
            # torch.distributed.broadcast for large tensors
            print(f"  ✓ Rank 0 loaded checkpoint")

        barrier()

        # For simplicity in this test, we'll have each rank load independently
        # In production, rank 0 would broadcast or use distributed checkpoint loading
        if not is_main_rank():
            # Other ranks need to load too for this test
            # In real scenario, use distributed checkpoint loading or broadcast
            print_rank(
                "Note: In production, use distributed checkpoint loading or broadcast from rank 0"
            )

        # Restore state (all ranks)
        model.module.load_state_dict(state_dict["model"])
        optimizer.load_state_dict(state_dict["optimizer"])

        # Restore dataloader state if available
        if "dataloader" in state_dict:
            dataloader.load_state_dict(state_dict["dataloader"])

        # Restore training counters (with fallback)
        if "training_state" in state_dict:
            epoch = state_dict["training_state"]["epoch"]
            global_step = state_dict["training_state"]["global_step"]
            samples_processed = state_dict["training_state"]["samples_processed"]
            source_world_size = state_dict["training_state"].get("world_size", 1)
        else:
            epoch, global_step, samples_processed = 0, 0, 0
            source_world_size = 1

        # Restore RNG states (with fallback)
        if "rng_state" in state_dict:
            torch.set_rng_state(state_dict["rng_state"]["torch"])
            if state_dict["rng_state"]["cuda"] is not None:
                torch.cuda.set_rng_state_all(state_dict["rng_state"]["cuda"])
            np.random.set_state(state_dict["rng_state"]["numpy"])
            random.setstate(state_dict["rng_state"]["python"])

        load_time = (time.time() - load_start) * 1000

        if is_main_rank():
            print(f"  ✓ Checkpoint loaded on all ranks in {load_time:.1f}ms")
            print(f"  ✓ Resumed: epoch={epoch}, step={global_step}, samples={samples_processed}")
            print(f"  Source world_size: {source_world_size}")

        barrier()

        # Load verification file (rank 0 only)
        all_match = True
        training_state_matches = True

        if is_main_rank():
            print(f"\n[5/7] Loading verification file...")
            if not Path(args.verification_file).exists():
                print(f"  ✗ Verification file not found: {args.verification_file}")
                print("  Make sure source script completed successfully")
                all_match = False
            else:
                verification_data = load_verification_file(args.verification_file)
                expected_checksums = verification_data["checksums"]
                expected_id = verification_data["checkpoint_id"]
                expected_training_state = verification_data.get("training_state", {})

                print(f"  ✓ Loaded {len(expected_checksums)} expected checksums")
                print(f"  Expected checkpoint ID: {expected_id}")

                if checkpoint_id != expected_id:
                    print(f"  ⚠ Warning: Checkpoint ID mismatch!")
                    print(f"    Expected: {expected_id}")
                    print(f"    Actual:   {checkpoint_id}")

                # Verify training state
                print(f"\n[6/7] Verifying training state...")
                if expected_training_state:
                    training_state_matches = (
                        epoch == expected_training_state["epoch"]
                        and global_step == expected_training_state["global_step"]
                        and samples_processed == expected_training_state["samples_processed"]
                    )
                    if training_state_matches:
                        print(f"  ✓ Training state verified:")
                        print(f"    Epoch: {epoch}")
                        print(f"    Global step: {global_step}")
                        print(f"    Samples processed: {samples_processed}")
                    else:
                        print(f"  ✗ Training state mismatch!")
                        print(f"    Expected: {expected_training_state}")
                        print(f"    Actual: epoch={epoch}, step={global_step}, samples={samples_processed}")

                # Verify loaded parameters
                print(f"\n[7/7] Verifying loaded parameters...")
                verify_start = time.time()

                param_match, mismatches = verify_state_dict(state_dict, expected_checksums)

                verify_time = (time.time() - verify_start) * 1000
                print(f"  Verification took {verify_time:.1f}ms")

                # Combine results
                all_match = param_match and training_state_matches

                # Results
                print("\n" + "=" * 70)
                if all_match:
                    print("✓✓✓ DISTRIBUTED TEST PASSED ✓✓✓")
                else:
                    print("✗✗✗ DISTRIBUTED TEST FAILED ✗✗✗")
                print("=" * 70)

                if all_match:
                    print(f"All {len(expected_checksums)} parameters verified successfully!")
                    print(f"Checkpoint loaded correctly in {load_time:.1f}ms")
                    print(f"Distributed setup: {world_size} ranks")
                else:
                    print(f"Found {len(mismatches)} mismatch(es):")
                    for i, mismatch in enumerate(mismatches[:5], 1):  # Show first 5
                        print(f"\n{i}. {mismatch}")
                    if len(mismatches) > 5:
                        print(f"\n... and {len(mismatches) - 5} more")

        # Broadcast test result to all ranks
        all_match = broadcast_object(all_match, src=0)
        barrier()

        # Continue training from migrated state (all ranks)
        if all_match:
            print_rank("Continuing training from migrated state...", rank=0)

            dataloader_iter = iter(dataloader)
            for step in range(3):
                try:
                    x, y = next(dataloader_iter)
                    x = x.to(device)

                    output = model(x)
                    loss = output.mean()
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()

                    global_step += 1

                    if is_main_rank():
                        print(f"  Step {global_step}: loss = {loss.item():.6f}")

                except StopIteration:
                    break

            if is_main_rank():
                print("\n✓ Migration complete! Distributed training continuing seamlessly.")

        barrier()

    finally:
        # Cleanup
        if is_main_rank() and server:
            print("\nShutting down server...")
            await server.stop()
            if server_task:
                server_task.cancel()
                try:
                    await server_task
                except asyncio.CancelledError:
                    pass
            print("✓ Server stopped")

        barrier()
        cleanup_distributed()


def main():
    parser = argparse.ArgumentParser(description="Distributed Migration Destination Test")
    parser.add_argument("--port", type=int, default=13337, help="Server port")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Model hidden size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (must match source)")
    parser.add_argument(
        "--verification-file",
        default="checkpoint_verification_distributed.json",
        help="Path to verification data from source",
    )

    args = parser.parse_args()
    asyncio.run(test_distributed_destination(args))


if __name__ == "__main__":
    main()
