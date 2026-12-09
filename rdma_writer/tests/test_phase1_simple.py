#!/usr/bin/env python3
"""
Simple Phase 1 test: Signal-based migration without external processes

This test validates the core Phase 1 functionality:
1. MigrationSignalHandler correctly parses signals and configs
2. ElasticMigrationCoordinator executes migration
3. MigrationReceiver waits for checkpoints
4. End-to-end checkpoint transfer works
"""

import asyncio
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed.checkpoint as dcp

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rdma_checkpoint import (
    CheckpointServer,
    RDMACheckpointWriter,
    LocalCheckpointReader,
    MigrationConfig,
    MigrationSignalHandler,
    ElasticMigrationCoordinator,
    MigrationReceiver,
)


# Simple model for testing
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 10)

    def forward(self, x):
        return self.fc(x)


def test_signal_handler():
    """Test MigrationSignalHandler correctly parses configs."""
    print("=" * 70)
    print("Test 1: Signal Handler Configuration Parsing")
    print("=" * 70)
    print()

    # Create temporary config file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        config_path = f.name
        config_data = {
            "destination_host": "192.0.2.3",
            "destination_port": 13337,
            "group_id": "test_group",
            "checkpoint_id": "test_ckpt",
            "deadline_seconds": 120.0,
        }
        json.dump(config_data, f)

    try:
        print(f"Config file: {config_path}")
        print(f"Config data: {config_data}")
        print()

        # Test from_dict
        print("[1/2] Testing MigrationConfig.from_dict()...")
        config = MigrationConfig.from_dict(config_data)

        assert config.destination_host == "192.0.2.3"
        assert config.destination_port == 13337
        assert config.group_id == "test_group"
        assert config.checkpoint_id == "test_ckpt"
        assert config.deadline_seconds == 120.0

        print("  ✓ Config parsed correctly")
        print()

        # Test signal handler
        print("[2/2] Testing MigrationSignalHandler...")
        handler = MigrationSignalHandler(
            rank=0,
            config_path_pattern=config_path,  # Use exact path for testing
        )

        # Manually trigger the signal handler
        handler._handle_sigusr1(signal.SIGUSR1, None)

        # Check that config was loaded
        loaded_config = handler.check_pending()
        assert loaded_config is not None, "Config should be loaded"
        assert loaded_config.destination_host == "192.0.2.3"
        assert loaded_config.destination_port == 13337

        print("  ✓ Signal handler loaded config correctly")
        print()

        print("=" * 70)
        print("✓ TEST 1 PASSED")
        print("=" * 70)
        print()
        return True

    except Exception as e:
        print()
        print("=" * 70)
        print("✗ TEST 1 FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False

    finally:
        os.unlink(config_path)


async def test_migration_flow():
    """Test complete migration flow: save -> transfer -> receive -> load."""
    print("=" * 70)
    print("Test 2: End-to-End Migration Flow")
    print("=" * 70)
    print()

    port = 13339
    checkpoint_id = f"test_ckpt_{int(time.time() * 1000)}"

    print(f"Configuration:")
    print(f"  Port: {port}")
    print(f"  Checkpoint ID: {checkpoint_id}")
    print()

    # Start server
    print("[1/5] Starting checkpoint server...")
    server = CheckpointServer(host="0.0.0.0", port=port)
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.5)
    print("  ✓ Server started")
    print()

    try:
        # Create source model and state
        print("[2/5] Creating source model and state...")
        torch.manual_seed(42)
        model = SimpleModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        # Do some training
        for _ in range(5):
            x = torch.randn(4, 10)
            loss = model(x).mean()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        state_dict = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": 5,
        }

        # Save original weights for comparison
        original_weights = {k: v.clone() for k, v in model.state_dict().items()}
        print("  ✓ Source state created")
        print()

        # Save checkpoint
        print("[3/5] Saving checkpoint via RDMA...")
        writer = RDMACheckpointWriter(
            remote_host="localhost",
            remote_port=port,
            checkpoint_id=checkpoint_id,
        )
        dcp.save(state_dict, storage_writer=writer)
        print("  ✓ Checkpoint saved")
        print()

        # Wait for checkpoint to arrive
        print("[4/5] Waiting for checkpoint on destination...")
        receiver = MigrationReceiver(server, expected_checkpoint_id=checkpoint_id)
        received_id = await receiver.wait_for_migration(timeout=10.0)
        assert received_id == checkpoint_id, f"Checkpoint ID mismatch: {received_id} != {checkpoint_id}"
        print(f"  ✓ Checkpoint received: {received_id}")
        print()

        # Load checkpoint
        print("[5/5] Loading checkpoint on destination...")
        torch.manual_seed(999)  # Different seed to create different initial weights
        dest_model = SimpleModel()
        dest_optimizer = torch.optim.SGD(dest_model.parameters(), lr=0.01)

        dest_state_dict = {
            "model": dest_model.state_dict(),
            "optimizer": dest_optimizer.state_dict(),
            "step": 0,
        }

        reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)
        dcp.load(dest_state_dict, storage_reader=reader)

        # Verify loaded state
        print("  Verifying loaded checkpoint...")

        # Check step counter
        assert dest_state_dict["step"] == 5, f"Step mismatch: {dest_state_dict['step']} != 5"

        # Check model weights
        for key in original_weights.keys():
            if not torch.allclose(original_weights[key], dest_state_dict["model"][key], rtol=1e-5):
                raise ValueError(f"Weight mismatch for {key}")

        print("  ✓ Checkpoint loaded and verified")
        print()

        print("=" * 70)
        print("✓ TEST 2 PASSED")
        print("=" * 70)
        print()
        return True

    except Exception as e:
        print()
        print("=" * 70)
        print("✗ TEST 2 FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False

    finally:
        await server.stop()
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass


async def test_coordinator():
    """Test ElasticMigrationCoordinator."""
    print("=" * 70)
    print("Test 3: ElasticMigrationCoordinator")
    print("=" * 70)
    print()

    port = 13340
    group_id = f"coord_test_{int(time.time() * 1000)}"

    # Start server
    print("[1/3] Starting checkpoint server...")
    server = CheckpointServer(host="0.0.0.0", port=port)
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.5)
    print("  ✓ Server started")
    print()

    try:
        print("[2/3] Testing coordinator migration execution...")

        # Create coordinator
        coordinator = ElasticMigrationCoordinator(
            rank=0,
            world_size=1,
        )

        # Manually set up a migration config (without signal)
        config = MigrationConfig(
            destination_host="localhost",
            destination_port=port,
            group_id=group_id,
        )
        coordinator._state.config = config
        coordinator._state.started_at = time.time()

        # Create test state
        torch.manual_seed(42)
        model = SimpleModel()
        state_dict = {
            "model": model.state_dict(),
            "step": 10,
        }

        # Execute migration
        print("  Executing migration...")
        coordinator.execute_migration(state_dict)

        # Verify migration state
        assert coordinator.migration_state.phase.value == "done", "Migration should be done"
        assert coordinator.migration_state.checkpoint_id is not None
        print(f"  ✓ Migration executed: {coordinator.migration_state.checkpoint_id}")
        print()

        # Verify checkpoint arrived
        print("[3/3] Verifying checkpoint on server...")
        await asyncio.sleep(0.5)

        ckpt = server.get_checkpoint(coordinator.migration_state.checkpoint_id)
        assert ckpt is not None, "Checkpoint should exist on server"
        assert ckpt.complete, "Checkpoint should be complete"

        print(f"  ✓ Checkpoint found on server")
        print()

        print("=" * 70)
        print("✓ TEST 3 PASSED")
        print("=" * 70)
        print()
        return True

    except Exception as e:
        print()
        print("=" * 70)
        print("✗ TEST 3 FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False

    finally:
        await server.stop()
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass


def main():
    """Run all Phase 1 tests."""
    print()
    print("=" * 70)
    print("PHASE 1 SIMPLE TESTS")
    print("=" * 70)
    print()

    # Test 1: Signal handler (synchronous)
    success1 = test_signal_handler()

    # Test 2 & 3: Async tests
    async def run_async_tests():
        success2 = await test_migration_flow()
        success3 = await test_coordinator()
        return success2 and success3

    success_async = asyncio.run(run_async_tests())

    # Final result
    success = success1 and success_async

    print()
    if success:
        print("=" * 70)
        print("ALL PHASE 1 SIMPLE TESTS PASSED ✓")
        print("=" * 70)
        sys.exit(0)
    else:
        print("=" * 70)
        print("SOME PHASE 1 SIMPLE TESTS FAILED ✗")
        print("=" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
