#!/usr/bin/env python3
"""
Test LocalCheckpointReader for same-machine loading.

This simulates the migration scenario where:
1. A remote GPU sends checkpoint to server via RDMA (simulated with writer to localhost)
2. Local training process loads from server memory (LocalCheckpointReader)

Usage:
    python examples/local_checkpoint_test.py
"""

import asyncio
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.distributed.checkpoint as dcp

from torchdata.stateful_dataloader import StatefulDataLoader
from rdma_checkpoint import (
    CheckpointServer,
    RDMACheckpointWriter,
    LocalCheckpointReader,
)
from data_utils import DummyDataset


class SimpleModel(nn.Module):
    """A simple model for testing."""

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


async def test_local_checkpoint(args):
    """Test local checkpoint loading."""

    # Start checkpoint server in background
    print(f"Starting checkpoint server on port {args.port}...")
    server = CheckpointServer(host="0.0.0.0", port=args.port, max_checkpoints=2)
    server_task = asyncio.create_task(server.start())

    # Give server time to start
    await asyncio.sleep(0.5)
    print("✓ Server started\n")

    try:
        # Create model and optimizer
        print(f"Creating model (hidden_size={args.hidden_size}) on {args.device}")
        model = SimpleModel(hidden_size=args.hidden_size).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Print model size
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        print(f"Model size: {param_bytes / 1e6:.2f} MB")

        # Create dataloader
        print("Creating StatefulDataLoader...")
        dataset = DummyDataset(size=1000, feature_dim=args.hidden_size)
        dataloader = StatefulDataLoader(
            dataset,
            batch_size=32,
            shuffle=True,
            num_workers=2,
            snapshot_every_n_steps=1,
        )
        print(f"✓ DataLoader created\n")

        # Training state
        epoch = 0
        global_step = 0
        samples_processed = 0

        # Simulate training steps with dataloader
        print("Simulating training steps with dataloader...")
        dataloader_iter = iter(dataloader)
        for step in range(3):
            x, y = next(dataloader_iter)
            x = x.to(args.device)
            loss = model(x).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1
            samples_processed += x.size(0)
            print(f"  Step {global_step}: loss = {loss.item():.6f}")
        print("✓ Training steps complete\n")

        # Save checkpoint via RDMA (simulates remote save to localhost)
        print(f"Saving checkpoint via RDMA to localhost:{args.port}...")
        state_dict_save = {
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
            }
        }

        writer = RDMACheckpointWriter(
            remote_host="localhost",
            remote_port=args.port,
        )
        dcp.save(state_dict_save, storage_writer=writer)
        checkpoint_id = writer.checkpoint_id
        print(f"✓ Checkpoint saved: {checkpoint_id}\n")

        # Give server time to finalize
        await asyncio.sleep(0.2)

        # Verify checkpoint is in server memory
        stored_ckpt = server.get_checkpoint(checkpoint_id)
        if not stored_ckpt:
            raise RuntimeError(f"Checkpoint {checkpoint_id} not found in server!")
        print(f"✓ Checkpoint verified in server memory")
        print(f"  Tensors: {len(stored_ckpt.tensors)}")
        print(f"  Bytes data: {len(stored_ckpt.bytes_data)}")
        print(f"  Total size: {stored_ckpt.size_bytes / 1e6:.2f} MB\n")

        # Load checkpoint via LocalCheckpointReader (fast local path)
        print("Loading checkpoint via LocalCheckpointReader...")
        model2 = SimpleModel(hidden_size=args.hidden_size).to(args.device)
        optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)

        # Initialize optimizer state (required for DCP to load optimizer state)
        x = torch.randn(32, args.hidden_size, device=args.device)
        model2(x).sum().backward()
        optimizer2.step()
        optimizer2.zero_grad()

        # Create dataloader for model2
        dataset2 = DummyDataset(size=1000, feature_dim=args.hidden_size)
        dataloader2 = StatefulDataLoader(
            dataset2,
            batch_size=32,
            shuffle=True,
            num_workers=2,
            snapshot_every_n_steps=1,
        )

        # Prepare state dict with placeholder structures
        # DCP requires non-empty structures (it only traverses leaf values)
        state_dict_load = {
            "model": model2.state_dict(),
            "optimizer": optimizer2.state_dict(),
            "dataloader": dataloader2.state_dict(),  # Actual state_dict, not empty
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
        }

        # Use LocalCheckpointReader - passes server instance directly
        reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)
        dcp.load(state_dict_load, storage_reader=reader)

        # Restore all state
        model2.load_state_dict(state_dict_load["model"])
        optimizer2.load_state_dict(state_dict_load["optimizer"])

        # Restore dataloader state if available
        if "dataloader" in state_dict_load:
            dataloader2.load_state_dict(state_dict_load["dataloader"])

        # Restore training counters (with fallback)
        if "training_state" in state_dict_load:
            epoch2 = state_dict_load["training_state"]["epoch"]
            global_step2 = state_dict_load["training_state"]["global_step"]
            samples_processed2 = state_dict_load["training_state"]["samples_processed"]
        else:
            epoch2, global_step2, samples_processed2 = 0, 0, 0

        # Restore RNG states (with fallback)
        if "rng_state" in state_dict_load:
            torch.set_rng_state(state_dict_load["rng_state"]["torch"])
            if state_dict_load["rng_state"]["cuda"] is not None:
                torch.cuda.set_rng_state_all(state_dict_load["rng_state"]["cuda"])
            np.random.set_state(state_dict_load["rng_state"]["numpy"])
            random.setstate(state_dict_load["rng_state"]["python"])

        print(f"✓ Checkpoint loaded: {reader.checkpoint_id}")
        print(f"✓ Training state: epoch={epoch2}, step={global_step2}, samples={samples_processed2}\n")

        # Verify parameters match
        print("Verifying checkpoint...")
        mismatches = []
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
            if not torch.allclose(p1, p2):
                mismatches.append(n1)
                print(f"  MISMATCH: {n1}")
            else:
                print(f"  OK: {n1}")

        if mismatches:
            raise RuntimeError(f"Parameter mismatches: {mismatches}")

        print("\n✓ All parameters verified!")
        print("✓ Local checkpoint loading test PASSED!")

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
    parser = argparse.ArgumentParser(description="LocalCheckpointReader Test")
    parser.add_argument("--port", type=int, default=13338, help="Server port")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Model hidden size")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()

    # Run async test
    asyncio.run(test_local_checkpoint(args))


if __name__ == "__main__":
    main()
