#!/usr/bin/env python3
"""
Elastic Migration MVP Example - Phase 1

Demonstrates live worker migration using RDMA checkpoint transfer with
signal-based triggering.

Scenario: 2 servers (source and destination)
- Source: Training worker that can be migrated via SIGUSR1
- Destination: Backup server that receives checkpoint and continues training

Usage:

    # Terminal 1 - Start destination (Server C)
    python examples/elastic_migration_mvp.py --mode destination --port 13337

    # Terminal 2 - Start source (Server A)
    python examples/elastic_migration_mvp.py --mode source

    # Terminal 3 - Trigger migration after a few seconds
    PID=$(pgrep -f "elastic_migration_mvp.py --mode source")
    echo '{"destination_host": "localhost", "destination_port": 13337}' > /tmp/migration_config_${PID}.json
    kill -SIGUSR1 $PID

Expected behavior:
- Source saves checkpoint via RDMA and exits
- Destination receives checkpoint and continues training
- Training state is preserved exactly
"""

import argparse
import asyncio
import os
import sys
import time

import numpy as np
import random
import torch
import torch.nn as nn
import torch.distributed.checkpoint as dcp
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
    MigrationReceiver,
)


# Simple model for testing
class SimpleModel(nn.Module):
    def __init__(self, hidden_size=8192):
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
    def __init__(self, size=1000, hidden_size=8192):
        self.size = size
        self.hidden_size = hidden_size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        x = torch.randn(self.hidden_size)
        y = torch.randn(self.hidden_size)
        return x, y


def run_source(args):
    """
    Source worker: train and migrate on SIGUSR1 signal.

    Workflow:
    1. Initialize model and start training
    2. Install migration signal handler
    3. At each iteration, check for migration signal
    4. If triggered, save checkpoint via RDMA and exit
    """
    print("=" * 70)
    print("ELASTIC MIGRATION SOURCE (Phase 1 MVP)")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # Initialize model
    print(f"\n[1/4] Initializing model (device={device}, seed={args.seed})...")
    model = SimpleModel(args.hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    # Initialize optimizer state
    dummy_input = torch.randn(args.batch_size, args.hidden_size, device=device)
    loss = model(dummy_input).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # Create dataloader
    dataset = DummyDataset(size=1000, hidden_size=args.hidden_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  PID: {os.getpid()}")

    # Setup migration coordinator
    print(f"\n[2/4] Installing migration signal handler...")
    coordinator = ElasticMigrationCoordinator(
        rank=0,
        world_size=1,
    )
    coordinator.install_signal_handler()

    print(f"  ✓ Listening for SIGUSR1")
    print(f"  To trigger migration, run:")
    print(f"    PID={os.getpid()}")
    print(f"    echo '{{\"destination_host\": \"<DEST_IP>\", \"destination_port\": <DEST_PORT>}}' > /tmp/migration_config_$PID.json")
    print(f"    kill -SIGUSR1 $PID")
    print(f"  Or use the trigger script:")
    print(f"    ./tests/trigger_migration.sh {os.getpid()} <DEST_IP> <DEST_PORT>")

    # Training loop
    print(f"\n[3/4] Starting training...")
    step = 0
    epoch = 0
    samples_processed = 0

    dataloader_iter = iter(dataloader)

    while True:
        try:
            x, y = next(dataloader_iter)
            x = x.to(device)

            # Training step
            loss = model(x).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            step += 1
            samples_processed += x.size(0)

            if step % 10 == 0:
                print(f"  Step {step}: loss = {loss.item():.6f}, samples = {samples_processed}")

        except StopIteration:
            epoch += 1
            dataloader_iter = iter(dataloader)

        # Check for migration at iteration boundaries
        migration = coordinator.check_migration_triggered()
        if migration:
            print(f"\n[4/4] Migration triggered!")
            print(f"  Destination: {migration.destination_host}:{migration.destination_port}")
            print(f"  Saving checkpoint...")

            # Prepare state dict
            state_dict = {
                "model": model.state_dict(),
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

            # Execute migration
            coordinator.execute_migration(state_dict)

            print("  ✓ Checkpoint sent successfully")
            print("\n" + "=" * 70)
            print("MIGRATION COMPLETE")
            print("=" * 70)
            print("Source worker exiting. Destination will continue training.")
            return

        # Simulate training time
        time.sleep(0.1)


async def run_destination(args):
    """
    Destination worker: receive checkpoint and continue training.

    Workflow:
    1. Start checkpoint server
    2. Wait for checkpoint to arrive
    3. Load checkpoint and restore training state
    4. Continue training
    """
    print("=" * 70)
    print("ELASTIC MIGRATION DESTINATION (Phase 1 MVP)")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")

    # Set seed for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    # Start checkpoint server
    print(f"\n[1/5] Starting CheckpointServer on port {args.port}...")
    print(f"  Write buffer size: {args.write_buffer_size / (1024**3):.1f} GB")
    server = CheckpointServer(host="0.0.0.0", port=args.port, write_buffer_size=args.write_buffer_size)
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.5)  # Give server time to start

    print(f"  ✓ Server listening on 0.0.0.0:{args.port}")
    print(f"  Waiting for checkpoint from source...")

    # Initialize model (for loading)
    print(f"\n[2/5] Initializing model (device={device}, seed={args.seed})...")
    model = SimpleModel(args.hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    # Initialize optimizer state
    dummy_input = torch.randn(args.batch_size, args.hidden_size, device=device)
    loss = model(dummy_input).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # Create dataloader
    dataset = DummyDataset(size=1000, hidden_size=args.hidden_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Wait for checkpoint
    print(f"\n[3/5] Waiting for checkpoint (timeout={args.timeout}s)...")
    receiver = MigrationReceiver(server)
    try:
        checkpoint_id = await receiver.wait_for_migration(timeout=args.timeout)
    except TimeoutError:
        print("  ✗ Timeout waiting for checkpoint")
        await server.stop()
        return

    print(f"  ✓ Received checkpoint: {checkpoint_id}")

    # Load checkpoint
    print(f"\n[4/5] Loading checkpoint...")
    state_dict = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "training_state": {
            "step": 0,
            "epoch": 0,
            "samples_processed": 0,
        },
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }

    reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)
    dcp.load(state_dict, storage_reader=reader)

    # Restore state
    model.load_state_dict(state_dict["model"])
    optimizer.load_state_dict(state_dict["optimizer"])

    step = state_dict["training_state"]["step"]
    epoch = state_dict["training_state"]["epoch"]
    samples_processed = state_dict["training_state"]["samples_processed"]

    # Restore RNG states
    torch.set_rng_state(state_dict["rng_state"]["torch"])
    if state_dict["rng_state"]["cuda"] is not None:
        torch.cuda.set_rng_state_all(state_dict["rng_state"]["cuda"])
    np.random.set_state(state_dict["rng_state"]["numpy"])
    random.setstate(state_dict["rng_state"]["python"])

    print(f"  ✓ Checkpoint loaded")
    print(f"  ✓ Resumed at: step={step}, epoch={epoch}, samples={samples_processed}")

    # Continue training
    print(f"\n[5/5] Continuing training for {args.continue_steps} steps...")

    dataloader_iter = iter(dataloader)

    for i in range(args.continue_steps):
        try:
            x, y = next(dataloader_iter)
            x = x.to(device)

            loss = model(x).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            step += 1
            samples_processed += x.size(0)

            print(f"  Step {step}: loss = {loss.item():.6f}, samples = {samples_processed}")

        except StopIteration:
            epoch += 1
            dataloader_iter = iter(dataloader)

    print("\n" + "=" * 70)
    print("DESTINATION COMPLETE")
    print("=" * 70)
    print(f"Final state: step={step}, epoch={epoch}, samples={samples_processed}")

    await server.stop()


def main():
    parser = argparse.ArgumentParser(description="Elastic Migration MVP (Phase 1)")
    parser.add_argument(
        "--mode",
        choices=["source", "destination"],
        required=True,
        help="Run as source (training worker) or destination (backup server)"
    )
    parser.add_argument("--port", type=int, default=13337, help="Port for destination server")
    parser.add_argument("--dest-host", type=str, default="localhost", help="[DEPRECATED] Destination specified in signal config")
    parser.add_argument("--dest-port", type=int, default=13337, help="[DEPRECATED] Destination specified in signal config")
    parser.add_argument("--hidden-size", type=int, default=8192, help="Model hidden size")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--timeout", type=float, default=120.0, help="Checkpoint wait timeout (destination mode)")
    parser.add_argument("--continue-steps", type=int, default=10, help="Steps to continue after migration (destination)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device")
    parser.add_argument("--write-buffer-size", type=int, default=16 * 1024 * 1024 * 1024,
                        help="Write buffer size in bytes for destination server (default: 16GB)")

    args = parser.parse_args()

    if args.mode == "source":
        run_source(args)
    else:
        asyncio.run(run_destination(args))


if __name__ == "__main__":
    main()
