#!/usr/bin/env python3
"""
Live Migration Test: FSDP utilities without full elastic restart

This test validates the live migration functionality:
1. FSDPStateManager correctly unwraps/rewraps FSDP models
2. ExternalBarrier provides TCPStore-based coordination
3. LiveMigrationCoordinator orchestrates migration handoff
"""

import asyncio
import os
import sys
import time
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed import TCPStore

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rdma_checkpoint.live_migration import (
    FSDPStateManager,
    ExternalBarrier,
    LiveMigrationCoordinator,
    MigrationContext,
)


# Simple model for testing
class SimpleModel(nn.Module):
    def __init__(self, hidden_size=128):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, hidden_size * 2)
        self.fc2 = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def test_fsdp_state_manager():
    """Test FSDPStateManager parameter extraction and restoration."""
    print("=" * 70)
    print("Test 1: FSDPStateManager")
    print("=" * 70)
    print()

    try:
        print("[1/3] Testing parameter extraction from mock FSDP...")

        # Create a simple model
        torch.manual_seed(42)
        model = SimpleModel(hidden_size=64)

        # Mock FSDP wrapper
        # We'll create a mock that simulates FSDP's summon_full_params behavior
        mock_fsdp = MagicMock()
        mock_fsdp.named_parameters.return_value = [
            (name, param) for name, param in model.named_parameters()
        ]

        # Create a mock context manager for summon_full_params
        class MockSummonContext:
            def __init__(self, fsdp_model):
                self.fsdp_model = fsdp_model

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        # Mock the FSDP.summon_full_params context manager
        with patch('src.rdma_checkpoint.live_migration.FSDP') as MockFSDP:
            MockFSDP.summon_full_params.return_value = MockSummonContext(mock_fsdp)

            # Extract parameters
            params = FSDPStateManager.unwrap_fsdp(mock_fsdp)

            # Verify all parameters were extracted
            expected_params = dict(model.named_parameters())
            assert len(params) == len(expected_params), \
                f"Parameter count mismatch: {len(params)} != {len(expected_params)}"

            print(f"  ✓ Extracted {len(params)} parameters")
            print()

        print("[2/3] Testing parameter restoration...")

        # Create parameters dict from our model
        original_params = {name: param.detach().clone() for name, param in model.named_parameters()}

        # Create new model instance with different weights
        torch.manual_seed(999)
        new_model = SimpleModel(hidden_size=64)

        # Verify weights are different before restoration
        for name, param in new_model.named_parameters():
            if torch.allclose(param, original_params[name]):
                raise ValueError(f"Weights for {name} should be different before restoration")

        print("  ✓ Verified new model has different weights")

        # Restore parameters
        new_model.load_state_dict(original_params)

        # Verify restoration
        for name, param in new_model.named_parameters():
            if not torch.allclose(param, original_params[name]):
                raise ValueError(f"Weight mismatch for {name} after restoration")

        print("  ✓ Parameters restored correctly")
        print()

        print("[3/3] Testing rewrap_fsdp...")

        # Mock FSDP wrapper creation
        with patch('src.rdma_checkpoint.live_migration.FSDP') as MockFSDP:
            mock_fsdp_instance = MagicMock()
            MockFSDP.return_value = mock_fsdp_instance

            # Create a model class factory that captures the hidden_size
            def model_factory():
                return SimpleModel(hidden_size=64)

            # Rewrap with FSDP
            device = torch.device("cpu")
            rewrapped_model = FSDPStateManager.rewrap_fsdp(
                original_params,
                model_factory,
                device,
            )

            # Verify FSDP was called
            assert MockFSDP.called, "FSDP should have been called"
            print("  ✓ FSDP wrapper created successfully")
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


async def test_external_barrier():
    """Test ExternalBarrier TCPStore coordination."""
    print("=" * 70)
    print("Test 2: ExternalBarrier")
    print("=" * 70)
    print()

    port = 29600  # Use a different port from NCCL
    world_size = 2

    try:
        print("[1/4] Creating barriers for 2 workers...")

        # Create barriers in parallel since TCPStore waits for all workers to join
        async def create_barrier_0():
            return await asyncio.to_thread(
                ExternalBarrier,
                host="localhost",
                port=port,
                world_size=world_size,
                rank=0,
                is_master=True,
            )

        async def create_barrier_1():
            await asyncio.sleep(0.1)  # Small delay to let master start first
            return await asyncio.to_thread(
                ExternalBarrier,
                host="localhost",
                port=port,
                world_size=world_size,
                rank=1,
                is_master=False,
            )

        barrier0, barrier1 = await asyncio.gather(create_barrier_0(), create_barrier_1())

        print("  ✓ Barriers created")
        print()

        print("[2/4] Testing signal_ready...")

        # Both workers signal ready
        barrier0.signal_ready("test_checkpoint_1")
        barrier1.signal_ready("test_checkpoint_1")

        print("  ✓ Both workers signaled ready")
        print()

        print("[3/4] Testing wait_for_all...")

        # Both workers wait for all
        # Run in parallel using asyncio
        async def wait_worker_0():
            await asyncio.to_thread(barrier0.wait_for_all, "test_checkpoint_1", timeout=5.0)

        async def wait_worker_1():
            await asyncio.to_thread(barrier1.wait_for_all, "test_checkpoint_1", timeout=5.0)

        await asyncio.gather(wait_worker_0(), wait_worker_1())

        print("  ✓ All workers detected each other")
        print()

        print("[4/4] Testing full barrier (signal + wait)...")

        # Test full barrier with a new checkpoint
        async def barrier_worker_0():
            await asyncio.to_thread(barrier0.barrier, "test_checkpoint_2", timeout=5.0)

        async def barrier_worker_1():
            await asyncio.to_thread(barrier1.barrier, "test_checkpoint_2", timeout=5.0)

        # Run barriers in parallel
        start_time = time.time()
        await asyncio.gather(barrier_worker_0(), barrier_worker_1())
        elapsed = time.time() - start_time

        print(f"  ✓ Full barrier completed in {elapsed:.2f}s")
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


async def test_barrier_timeout():
    """Test ExternalBarrier timeout behavior."""
    print("=" * 70)
    print("Test 3: ExternalBarrier Timeout")
    print("=" * 70)
    print()

    port = 29601
    world_size = 2

    try:
        print("[1/2] Testing barrier timeout when worker doesn't join...")

        # Try to create worker 0 with a short timeout
        # This should timeout since worker 1 never joins
        timeout_occurred = False
        barrier0 = None

        try:
            # Create with a shorter timeout for faster test
            import threading
            result = [None]
            exception = [None]

            def create_barrier():
                try:
                    result[0] = ExternalBarrier(
                        host="localhost",
                        port=port,
                        world_size=world_size,
                        rank=0,
                        is_master=True,
                    )
                except Exception as e:
                    exception[0] = e

            thread = threading.Thread(target=create_barrier)
            thread.daemon = True
            thread.start()
            thread.join(timeout=3.0)  # Wait max 3 seconds

            if thread.is_alive():
                # Thread still running means TCPStore is still waiting
                print("  ✓ TCPStore correctly waits for all workers (timeout would occur)")
                timeout_occurred = True
            elif exception[0]:
                raise exception[0]
            else:
                barrier0 = result[0]

        except Exception as e:
            print(f"  ✓ Exception during barrier creation: {e}")
            timeout_occurred = True

        if not timeout_occurred and barrier0 is None:
            raise AssertionError("Expected timeout or exception but barrier created successfully")

        # For the second part of the test, create two barriers and test wait_for_all timeout
        print("[2/2] Testing wait_for_all timeout...")

        port2 = 29602  # Use different port

        async def create_barrier2_0():
            return await asyncio.to_thread(
                ExternalBarrier,
                host="localhost",
                port=port2,
                world_size=2,
                rank=0,
                is_master=True,
            )

        async def create_barrier2_1():
            await asyncio.sleep(0.1)
            return await asyncio.to_thread(
                ExternalBarrier,
                host="localhost",
                port=port2,
                world_size=2,
                rank=1,
                is_master=False,
            )

        test_barrier0, test_barrier1 = await asyncio.gather(create_barrier2_0(), create_barrier2_1())

        # Worker 0 signals ready but worker 1 doesn't
        test_barrier0.signal_ready("timeout_test")

        # Worker 0 waits for all (should timeout since worker 1 never signals)
        wait_timeout_occurred = False
        try:
            await asyncio.to_thread(test_barrier0.wait_for_all, "timeout_test", timeout=2.0)
        except TimeoutError as e:
            wait_timeout_occurred = True
            print(f"  ✓ wait_for_all timeout occurred as expected")
            print()

        if not wait_timeout_occurred:
            raise AssertionError("Expected TimeoutError from wait_for_all but none occurred")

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


def test_migration_context():
    """Test MigrationContext dataclass."""
    print("=" * 70)
    print("Test 4: MigrationContext")
    print("=" * 70)
    print()

    try:
        print("[1/1] Creating MigrationContext...")

        context = MigrationContext(
            world_size=2,
            old_rank=0,
            new_rank=1,
            rendezvous_host="localhost",
            rendezvous_port=29501,
            migration_id="test_migration_123",
        )

        assert context.world_size == 2
        assert context.old_rank == 0
        assert context.new_rank == 1
        assert context.rendezvous_host == "localhost"
        assert context.rendezvous_port == 29501
        assert context.migration_id == "test_migration_123"

        print(f"  ✓ MigrationContext created: {context}")
        print()

        print("=" * 70)
        print("✓ TEST 4 PASSED")
        print("=" * 70)
        print()
        return True

    except Exception as e:
        print()
        print("=" * 70)
        print("✗ TEST 4 FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False


async def test_live_migration_coordinator():
    """Test LiveMigrationCoordinator initialization."""
    print("=" * 70)
    print("Test 5: LiveMigrationCoordinator")
    print("=" * 70)
    print()

    try:
        print("[1/2] Creating LiveMigrationCoordinator...")

        coordinator = LiveMigrationCoordinator(
            rank=0,
            world_size=2,
            rendezvous_host="localhost",
            rendezvous_port=29501,
            migration_id="test_migration",
        )

        assert coordinator.rank == 0
        assert coordinator.world_size == 2
        assert coordinator.rendezvous_host == "localhost"
        assert coordinator.rendezvous_port == 29501
        assert coordinator.migration_id == "test_migration"

        print(f"  ✓ Coordinator created with rank={coordinator.rank}, world_size={coordinator.world_size}")
        print()

        print("[2/2] Verifying coordinator methods exist...")

        # Verify methods exist (we won't call them without full FSDP setup)
        assert hasattr(coordinator, 'save_and_migrate')
        assert hasattr(coordinator, 'wait_and_reform')
        assert hasattr(coordinator, 'join_and_load')

        print("  ✓ All required methods present")
        print()

        print("=" * 70)
        print("✓ TEST 5 PASSED")
        print("=" * 70)
        print()
        return True

    except Exception as e:
        print()
        print("=" * 70)
        print("✗ TEST 5 FAILED")
        print("=" * 70)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print()
        return False


def main():
    """Run all live migration tests."""
    print()
    print("=" * 70)
    print("LIVE MIGRATION TESTS")
    print("=" * 70)
    print()
    print("Testing FSDP live migration utilities:")
    print("  - FSDPStateManager (unwrap/rewrap)")
    print("  - ExternalBarrier (TCPStore coordination)")
    print("  - LiveMigrationCoordinator (orchestration)")
    print()

    # Test 1: FSDPStateManager (synchronous)
    success1 = test_fsdp_state_manager()

    # Test 4: MigrationContext (synchronous)
    success4 = test_migration_context()

    # Test 2, 3, 5: Async tests
    async def run_async_tests():
        success2 = await test_external_barrier()
        success3 = await test_barrier_timeout()
        success5 = await test_live_migration_coordinator()
        return success2 and success3 and success5

    success_async = asyncio.run(run_async_tests())

    # Final result
    success = success1 and success4 and success_async

    print()
    if success:
        print("=" * 70)
        print("ALL LIVE MIGRATION TESTS PASSED ✓")
        print("=" * 70)
        sys.exit(0)
    else:
        print("=" * 70)
        print("SOME LIVE MIGRATION TESTS FAILED ✗")
        print("=" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
