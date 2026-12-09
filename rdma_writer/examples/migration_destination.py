#!/usr/bin/env python3
"""
Destination node for GPU migration test.

This node:
1. Starts CheckpointServer in background (same process)
2. Initializes model and begins training
3. Waits for checkpoint from source node via RDMA
4. Loads checkpoint locally using LocalCheckpointReader
5. Continues training seamlessly

Usage:
    python examples/migration_destination.py --port 13337 --device cuda

Then run migration_source.py from another terminal/machine to send checkpoint.
"""

import asyncio
import argparse
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.distributed.checkpoint as dcp

from torchdata.stateful_dataloader import StatefulDataLoader
from rdma_checkpoint import CheckpointServer, LocalCheckpointReader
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


async def migration_destination(args):
    """
    Destination node that receives checkpoint via RDMA and loads locally.

    This simulates the migration destination where:
    - CheckpointServer runs in the same process as training
    - Source sends checkpoint via RDMA network
    - Load checkpoint directly from server memory (no IPC, no disk)
    - Continue training immediately
    """
    # Start checkpoint server in background (same process)
    print(f"Starting CheckpointServer on port {args.port}...")
    server = CheckpointServer(host="0.0.0.0", port=args.port, max_checkpoints=2)
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.5)
    print(f"✓ CheckpointServer listening on port {args.port}\n")

    try:
        # Initialize model on GPU
        print(f"Initializing model (hidden_size={args.hidden_size}) on {args.device}")
        model = SimpleModel(hidden_size=args.hidden_size).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        print(f"Model size: {param_bytes / 1e6:.2f} MB")

        # Initialize optimizer state (required for DCP to load optimizer state)
        print("Initializing optimizer state...")
        x = torch.randn(32, args.hidden_size, device=args.device)
        model(x).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        print("✓ Optimizer initialized\n")

        # Create dataloader with same configuration as source
        print("Creating StatefulDataLoader...")
        dataset = DummyDataset(size=1000, feature_dim=args.hidden_size)
        dataloader = StatefulDataLoader(
            dataset,
            batch_size=32,
            shuffle=True,
            num_workers=2,
            snapshot_every_n_steps=1,
        )
        print(f"✓ DataLoader created: {len(dataset)} samples, batch_size=32\n")

        # Training state trackers
        epoch = 0
        global_step = 0
        samples_processed = 0

        # Do some initial training (optional)
        if args.initial_training:
            print("Performing initial training steps...")
            for step in range(3):
                x = torch.randn(32, args.hidden_size, device=args.device)
                loss = model(x).sum()
                loss.backward()
                optimizer.step()
                print(f"  Step {step}: loss = {loss.item():.6f}")
            print()

        # Wait for checkpoint from source node
        print("=" * 60)
        print("WAITING FOR CHECKPOINT FROM SOURCE NODE")
        print("=" * 60)
        print(f"Run migration_source.py from source node to send checkpoint")
        print(f"Example: python migration_source.py <this_host> --port {args.port}\n")

        # Poll for checkpoint arrival
        while not server.latest_checkpoint_id:
            await asyncio.sleep(0.1)

        checkpoint_id = server.latest_checkpoint_id
        print(f"✓ Received checkpoint: {checkpoint_id}")

        # Get checkpoint info
        stored_ckpt = server.get_checkpoint(checkpoint_id)
        print(f"  Tensors: {len(stored_ckpt.tensors)}")
        print(f"  Size: {stored_ckpt.size_bytes / 1e6:.2f} MB\n")

        # Load checkpoint locally (FAST - direct memory access)
        print("Loading checkpoint locally...")
        start = time.time()

        # Initialize state_dict with placeholder structures
        # DCP requires non-empty structures (it only traverses leaf values)
        state_dict = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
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

        # LocalCheckpointReader: direct access to server memory
        reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)
        dcp.load(state_dict, storage_reader=reader)

        # Extract checkpoint_id from loaded metadata (if available)
        if "_checkpoint_metadata" in state_dict and state_dict["_checkpoint_metadata"]["checkpoint_id"]:
            loaded_checkpoint_id = state_dict["_checkpoint_metadata"]["checkpoint_id"]
            checkpoint_id = loaded_checkpoint_id  # Use loaded ID as ground truth
            print(f"✓ Checkpoint ID from metadata: {checkpoint_id}")

        # Restore all state
        model.load_state_dict(state_dict["model"])
        optimizer.load_state_dict(state_dict["optimizer"])

        # Restore dataloader state if available
        if "dataloader" in state_dict:
            dataloader.load_state_dict(state_dict["dataloader"])  # KEY: exact batch position

        # Restore training counters (with fallback)
        if "training_state" in state_dict:
            epoch = state_dict["training_state"]["epoch"]
            global_step = state_dict["training_state"]["global_step"]
            samples_processed = state_dict["training_state"]["samples_processed"]
        else:
            epoch, global_step, samples_processed = 0, 0, 0

        # Restore RNG states for deterministic resumption (with fallback)
        if "rng_state" in state_dict:
            torch.set_rng_state(state_dict["rng_state"]["torch"])
            if state_dict["rng_state"]["cuda"] is not None:
                torch.cuda.set_rng_state_all(state_dict["rng_state"]["cuda"])
            np.random.set_state(state_dict["rng_state"]["numpy"])
            random.setstate(state_dict["rng_state"]["python"])

        load_time = (time.time() - start) * 1000
        print(f"✓ Checkpoint loaded in {load_time:.1f}ms")
        print(f"✓ Resumed: epoch={epoch}, step={global_step}, samples={samples_processed}\n")

        # Continue training from migrated state
        print("=" * 60)
        print("CONTINUING TRAINING FROM MIGRATED STATE")
        print("=" * 60)
        print(f"Resuming from step {global_step}, epoch {epoch}")

        # CRITICAL: Create iterator AFTER loading state
        dataloader_iter = iter(dataloader)

        for step in range(5):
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

        print("\n✓ Migration complete! Training continuing seamlessly.")

    finally:
        # Cleanup
        print("\nShutting down server...")
        await server.stop()
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass
        print("✓ Server stopped")


def main():
    parser = argparse.ArgumentParser(description="Migration Destination Node")
    parser.add_argument("--port", type=int, default=13337, help="Server port")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Model hidden size")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--initial-training", action="store_true",
                       help="Do some initial training before migration")

    args = parser.parse_args()

    # Run async migration destination
    asyncio.run(migration_destination(args))


if __name__ == "__main__":
    main()
