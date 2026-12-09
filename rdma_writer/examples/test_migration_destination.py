#!/usr/bin/env python3
"""
Test script for migration destination node.

This script:
1. Starts CheckpointServer in background
2. Initializes model (same seed as source)
3. Waits for checkpoint from source
4. IMMEDIATELY loads upon receipt
5. Verifies loaded parameters against source checksums
6. Reports PASS/FAIL with detailed results

Usage:
    # Start destination first
    python examples/test_migration_destination.py --port 13337

    # Then run source from another terminal
    python examples/test_migration_source.py localhost --port 13337
"""

import asyncio
import argparse
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.distributed.checkpoint as dcp
from pathlib import Path

from torchdata.stateful_dataloader import StatefulDataLoader
from rdma_checkpoint import CheckpointServer, LocalCheckpointReader
from test_utils import compute_state_dict_checksums, load_verification_file, verify_state_dict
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


async def test_destination(args):
    """Run migration destination test."""
    print("=" * 70)
    print("MIGRATION DESTINATION TEST")
    print("=" * 70)

    # Start checkpoint server
    print(f"\n[1/6] Starting CheckpointServer on port {args.port}...")
    server = CheckpointServer(host="0.0.0.0", port=args.port, max_checkpoints=2)
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.5)
    print(f"  ✓ Server listening")

    try:
        # Set seed (must match source)
        torch.manual_seed(args.seed)
        if args.device == "cuda":
            torch.cuda.manual_seed(args.seed)

        # Initialize model
        print(f"\n[2/6] Initializing model (seed={args.seed})...")
        model = SimpleModel(hidden_size=args.hidden_size).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        param_count = sum(p.numel() for p in model.parameters())
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        print(f"  Parameters: {param_count:,} ({param_bytes / 1e6:.2f} MB)")

        # CRITICAL: Initialize optimizer state with a dummy step
        # DCP requires optimizer state to exist before loading into it
        print(f"  Initializing optimizer state...")
        x = torch.randn(32, args.hidden_size, device=args.device)
        loss = model(x).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        print(f"  ✓ Optimizer state initialized")

        # Create dataloader with same configuration as source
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

        # Wait for checkpoint
        print(f"\n[3/6] Waiting for checkpoint from source...")
        print("  (Run test_migration_source.py from source node)")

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

        # IMMEDIATELY LOAD (this is the key test requirement)
        print(f"\n[4/6] Loading checkpoint IMMEDIATELY...")
        load_start = time.time()

        # Initialize state_dict with placeholder structures
        # DCP requires non-empty structures (it only traverses leaf values)
        print(f"  [TIMING] Creating state_dict placeholders...", flush=True)
        sd_start = time.time()

        model_sd_start = time.time()
        model_sd = model.state_dict()
        print(f"  [TIMING] model.state_dict() took {(time.time() - model_sd_start)*1000:.1f}ms", flush=True)

        opt_sd_start = time.time()
        opt_sd = optimizer.state_dict()
        print(f"  [TIMING] optimizer.state_dict() took {(time.time() - opt_sd_start)*1000:.1f}ms", flush=True)

        state_dict = {
            "model": model_sd,
            "optimizer": opt_sd,
            "dataloader": dataloader.state_dict(),  # Actual state_dict, not empty
            "training_state": {
                "epoch": 0,
                "global_step": 0,
                "samples_processed": 0,
            },
            "rng_state": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "_checkpoint_metadata": {
                "checkpoint_id": None,
                "timestamp": 0.0,
                "source": "",
            },
        }

        # LocalCheckpointReader: direct memory access
        reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)

        dcp_start = time.time()
        dcp.load(state_dict, storage_reader=reader)
        dcp_time = (time.time() - dcp_start) * 1000
        print(f"  [TIMING] dcp.load() took {dcp_time:.1f}ms", flush=True)

        # Extract checkpoint_id from loaded metadata (if available)
        if "_checkpoint_metadata" in state_dict and state_dict["_checkpoint_metadata"]["checkpoint_id"]:
            loaded_checkpoint_id = state_dict["_checkpoint_metadata"]["checkpoint_id"]
            checkpoint_id = loaded_checkpoint_id  # Use loaded ID as ground truth
            print(f"  ✓ Checkpoint ID from metadata: {checkpoint_id}")

        # Restore all state
        model_start = time.time()
        model.load_state_dict(state_dict["model"])
        model_time = (time.time() - model_start) * 1000
        print(f"  [TIMING] model.load_state_dict() took {model_time:.1f}ms", flush=True)

        opt_start = time.time()
        optimizer.load_state_dict(state_dict["optimizer"])
        opt_time = (time.time() - opt_start) * 1000
        print(f"  [TIMING] optimizer.load_state_dict() took {opt_time:.1f}ms", flush=True)

        # Access dataloader state if it exists (backward compatible)
        if "dataloader" in state_dict:
            dataloader.load_state_dict(state_dict["dataloader"])
        else:
            print(f"  ⚠ Warning: No dataloader state in checkpoint")

        # Restore training counters (with fallback for backward compatibility)
        if "training_state" in state_dict:
            epoch = state_dict["training_state"]["epoch"]
            global_step = state_dict["training_state"]["global_step"]
            samples_processed = state_dict["training_state"]["samples_processed"]
        else:
            print(f"  ⚠ Warning: No training_state in checkpoint")
            epoch, global_step, samples_processed = 0, 0, 0

        # Restore RNG states (with fallback for backward compatibility)
        if "rng_state" in state_dict:
            torch.set_rng_state(state_dict["rng_state"]["torch"])
            if state_dict["rng_state"]["cuda"] is not None:
                torch.cuda.set_rng_state_all(state_dict["rng_state"]["cuda"])
            np.random.set_state(state_dict["rng_state"]["numpy"])
            random.setstate(state_dict["rng_state"]["python"])
        else:
            print(f"  ⚠ Warning: No rng_state in checkpoint")

        load_time = (time.time() - load_start) * 1000
        print(f"  ✓ Loaded in {load_time:.1f}ms")
        print(f"  ✓ Resumed: epoch={epoch}, step={global_step}, samples={samples_processed}")

        # Load verification file
        print(f"\n[5/6] Loading verification file...")
        if not Path(args.verification_file).exists():
            print(f"  ✗ Verification file not found: {args.verification_file}")
            print("  Make sure source script completed successfully")
            return

        verification_data = load_verification_file(args.verification_file)
        expected_checksums = verification_data["checksums"]
        expected_id = verification_data["checkpoint_id"]

        print(f"  ✓ Loaded {len(expected_checksums)} expected checksums")
        print(f"  Expected checkpoint ID: {expected_id}")

        if checkpoint_id != expected_id:
            print(f"  ℹ Info: Checkpoint ID differs from verification file")
            print(f"    Verification file: {expected_id}")
            print(f"    Loaded checkpoint: {checkpoint_id}")
            print(f"    Using loaded checkpoint ID as ground truth")

        # Verify training state matches
        print(f"\n[6/7] Verifying training state...")
        expected_training_state = verification_data.get("training_state", {})
        training_state_matches = True
        if expected_training_state:
            training_state_matches = (
                epoch == expected_training_state["epoch"] and
                global_step == expected_training_state["global_step"] and
                samples_processed == expected_training_state["samples_processed"]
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

        all_match, mismatches = verify_state_dict(state_dict, expected_checksums)

        verify_time = (time.time() - verify_start) * 1000
        print(f"  Verification took {verify_time:.1f}ms")

        # Combine results
        all_match = all_match and training_state_matches

        # Results
        print("\n" + "=" * 70)
        if all_match:
            print("✓✓✓ TEST PASSED ✓✓✓")
        else:
            print("✗✗✗ TEST FAILED ✗✗✗")
        print("=" * 70)

        if all_match:
            print(f"All {len(expected_checksums)} parameters verified successfully!")
            print(f"Checkpoint loaded correctly in {load_time:.1f}ms")
        else:
            print(f"Found {len(mismatches)} mismatch(es):")
            for i, mismatch in enumerate(mismatches, 1):
                print(f"\n{i}. {mismatch}")

        # Performance summary
        print("\n" + "-" * 70)
        print("PERFORMANCE SUMMARY")
        print("-" * 70)
        print(f"Wait time:         {wait_time:.1f}ms")
        print(f"Load time:         {load_time:.1f}ms")
        print(f"Verification time: {verify_time:.1f}ms")
        print(f"Total time:        {wait_time + load_time + verify_time:.1f}ms")

    finally:
        # Cleanup
        print("\n" + "-" * 70)
        print("Shutting down server...")
        await server.stop()
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass
        print("✓ Server stopped")


def main():
    parser = argparse.ArgumentParser(description="Migration Destination Test")
    parser.add_argument("--port", type=int, default=13337, help="Server port")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Model hidden size")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (must match source)")
    parser.add_argument("--verification-file", default="checkpoint_verification.json",
                       help="Path to verification data from source")

    args = parser.parse_args()
    asyncio.run(test_destination(args))


if __name__ == "__main__":
    main()
