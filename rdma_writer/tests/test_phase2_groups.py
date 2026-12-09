#!/usr/bin/env python3
"""
Test Phase 2: Multi-rank checkpoint groups

This test demonstrates checkpoint groups for multi-worker scenarios:
1. Start checkpoint server
2. Simulate multiple ranks saving to a checkpoint group
3. Verify all shards are received and aggregated
4. Test loading from the checkpoint group
"""

import asyncio
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.distributed.checkpoint as dcp

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rdma_checkpoint import (
    CheckpointServer,
    RDMACheckpointWriter,
    GroupCheckpointReader,
    MigrationReceiver,
)


# Simple model for testing
class SimpleModel(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size * 2)
        self.fc2 = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


async def simulate_rank_checkpoint(rank, world_size, group_id, port):
    """Simulate a single rank saving its checkpoint to a group."""
    print(f"  [Rank {rank}] Creating model and state...")

    # Create model with rank-specific seed for different weights
    torch.manual_seed(42 + rank)
    model = SimpleModel(hidden_size=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Initialize optimizer state
    dummy_input = torch.randn(4, 128)
    loss = model(dummy_input).mean()
    loss.backward()
    optimizer.step()

    # Create state dict
    state_dict = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rank_info": {
            "rank": rank,
            "world_size": world_size,
            "step": 100 + rank * 10,
        },
    }

    print(f"  [Rank {rank}] Saving checkpoint to group {group_id}...")

    # Create writer with group parameters
    writer = RDMACheckpointWriter(
        remote_host="localhost",
        remote_port=port,
        checkpoint_id=f"ckpt_rank_{rank}",
        group_id=group_id,
        rank=rank,
        world_size=world_size,
    )

    # Save checkpoint
    dcp.save(state_dict, storage_writer=writer)

    print(f"  [Rank {rank}] ✓ Checkpoint saved")
    return state_dict


async def load_rank_checkpoint(server, group_id, rank, expected_state):
    """Load and verify a checkpoint from a group."""
    print(f"  [Rank {rank}] Loading checkpoint from group {group_id}...")

    # Create fresh model
    torch.manual_seed(42 + rank)  # Same seed as saving
    model = SimpleModel(hidden_size=128)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Initialize optimizer state
    dummy_input = torch.randn(4, 128)
    loss = model(dummy_input).mean()
    loss.backward()
    optimizer.step()

    # Create state dict for loading
    state_dict = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rank_info": {
            "rank": -1,
            "world_size": -1,
            "step": -1,
        },
    }

    # Create group reader for this rank
    reader = GroupCheckpointReader(
        server,
        group_id=group_id,
        rank=rank,
    )

    # Load checkpoint
    dcp.load(state_dict, storage_reader=reader)

    # Verify loaded data matches expected
    print(f"  [Rank {rank}] Verifying loaded checkpoint...")

    # Check rank info
    assert state_dict["rank_info"]["rank"] == rank, f"Rank mismatch: {state_dict['rank_info']['rank']} != {rank}"
    assert state_dict["rank_info"]["step"] == 100 + rank * 10, f"Step mismatch"

    # Check model weights (should match original)
    for key in expected_state["model"].keys():
        expected_tensor = expected_state["model"][key]
        loaded_tensor = state_dict["model"][key]
        if not torch.allclose(expected_tensor, loaded_tensor, rtol=1e-5):
            raise ValueError(f"Model weight mismatch for {key}")

    print(f"  [Rank {rank}] ✓ Checkpoint verified")


async def test_phase2_groups():
    """Main test function for Phase 2 checkpoint groups."""
    print("=" * 70)
    print("Phase 2 Test: Multi-Rank Checkpoint Groups")
    print("=" * 70)
    print()

    # Configuration
    world_size = 3
    group_id = f"test_group_{int(time.time() * 1000)}"
    port = 13337

    print(f"Configuration:")
    print(f"  World size: {world_size}")
    print(f"  Group ID: {group_id}")
    print(f"  Port: {port}")
    print()

    # Step 1: Start checkpoint server
    print("[1/5] Starting checkpoint server...")
    server = CheckpointServer(host="0.0.0.0", port=port)
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.5)  # Give server time to start
    print("  ✓ Server started")
    print()

    try:
        # Step 2: Simulate multiple ranks saving checkpoints
        print(f"[2/5] Simulating {world_size} ranks saving checkpoints...")

        # Save checkpoints from all ranks concurrently
        save_tasks = [
            simulate_rank_checkpoint(rank, world_size, group_id, port)
            for rank in range(world_size)
        ]
        saved_states = await asyncio.gather(*save_tasks)

        print(f"  ✓ All {world_size} ranks saved their checkpoints")
        print()

        # Step 3: Wait for group completion
        print("[3/5] Waiting for checkpoint group to complete...")
        receiver = MigrationReceiver(server, expected_group_id=group_id)

        try:
            completed_group_id = await receiver.wait_for_group_migration(timeout=10.0)
            print(f"  ✓ Checkpoint group complete: {completed_group_id}")
        except TimeoutError:
            print("  ✗ Timeout waiting for checkpoint group!")
            raise

        print()

        # Step 4: Verify group metadata
        print("[4/5] Verifying checkpoint group metadata...")
        group = server.get_checkpoint_group(group_id)

        assert group is not None, "Group not found!"
        assert group.complete, "Group not marked as complete!"
        assert len(group.shards) == world_size, f"Expected {world_size} shards, got {len(group.shards)}"
        assert group.metadata.is_complete, "Group metadata not complete!"

        print(f"  ✓ Group has {len(group.shards)} shards")
        print(f"  ✓ Total size: {group.size_bytes / 1e6:.2f} MB")
        print()

        # Step 5: Load and verify all shards
        print(f"[5/5] Loading and verifying all {world_size} shards...")

        load_tasks = [
            load_rank_checkpoint(server, group_id, rank, saved_states[rank])
            for rank in range(world_size)
        ]
        await asyncio.gather(*load_tasks)

        print(f"  ✓ All {world_size} shards loaded and verified")
        print()

        # Success!
        print("=" * 70)
        print("✓ PHASE 2 TEST PASSED")
        print("=" * 70)
        print("Results:")
        print(f"  - Successfully saved {world_size} checkpoint shards")
        print(f"  - Server correctly aggregated shards into group")
        print(f"  - All shards loaded and verified")
        print(f"  - Group size: {group.size_bytes / 1e6:.2f} MB")
        print()

        return True

    except Exception as e:
        print()
        print("=" * 70)
        print("✗ PHASE 2 TEST FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False

    finally:
        # Cleanup
        print("Cleaning up...")
        await server.stop()
        server_task.cancel()
        try:
            await server_task
        except asyncio.CancelledError:
            pass
        print("  ✓ Server stopped")


async def test_group_completion_detection():
    """Test that the server correctly detects when a group is complete."""
    print()
    print("=" * 70)
    print("Additional Test: Group Completion Detection")
    print("=" * 70)
    print()

    world_size = 2
    group_id = f"completion_test_{int(time.time() * 1000)}"
    port = 13338  # Different port

    print(f"Configuration:")
    print(f"  World size: {world_size}")
    print(f"  Group ID: {group_id}")
    print()

    # Start server
    print("[1/3] Starting checkpoint server...")
    server = CheckpointServer(host="0.0.0.0", port=port)
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.5)
    print("  ✓ Server started")
    print()

    try:
        # Save only 1 out of 2 shards
        print("[2/3] Saving shard 0 (incomplete group)...")
        await simulate_rank_checkpoint(0, world_size, group_id, port)
        await asyncio.sleep(0.5)

        # Check that group is NOT complete
        group = server.get_checkpoint_group(group_id)
        if group is not None:
            print(f"  ✗ Group should still be pending, but found in completed groups!")
            return False

        # Check pending groups
        pending_group = server._pending_groups.get(group_id)
        if pending_group is None:
            print(f"  ✗ Group not found in pending groups!")
            return False

        print(f"  ✓ Group correctly in pending state ({len(pending_group.shards)}/{world_size} shards)")
        print()

        # Save second shard
        print("[3/3] Saving shard 1 (completing group)...")
        await simulate_rank_checkpoint(1, world_size, group_id, port)
        await asyncio.sleep(0.5)

        # Now group should be complete
        group = server.get_checkpoint_group(group_id)
        if group is None:
            print(f"  ✗ Group should be complete but not found!")
            return False

        if not group.complete:
            print(f"  ✗ Group found but not marked as complete!")
            return False

        if len(group.shards) != world_size:
            print(f"  ✗ Expected {world_size} shards, got {len(group.shards)}")
            return False

        print(f"  ✓ Group correctly marked as complete with {len(group.shards)} shards")
        print()

        print("=" * 70)
        print("✓ GROUP COMPLETION DETECTION TEST PASSED")
        print("=" * 70)
        print()

        return True

    except Exception as e:
        print()
        print("=" * 70)
        print("✗ GROUP COMPLETION DETECTION TEST FAILED")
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
    """Run all Phase 2 tests."""
    async def run_all_tests():
        # Test 1: Basic checkpoint groups
        success1 = await test_phase2_groups()

        # Test 2: Group completion detection
        success2 = await test_group_completion_detection()

        return success1 and success2

    success = asyncio.run(run_all_tests())

    if success:
        print("=" * 70)
        print("ALL PHASE 2 TESTS PASSED ✓")
        print("=" * 70)
        sys.exit(0)
    else:
        print("=" * 70)
        print("SOME PHASE 2 TESTS FAILED ✗")
        print("=" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
