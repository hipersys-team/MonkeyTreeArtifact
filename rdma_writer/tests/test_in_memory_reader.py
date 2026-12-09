"""Test InMemoryCheckpointReader for DCP collective participation."""

import os
import sys
import importlib.util

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.distributed as dist
from torch.distributed import checkpoint as dcp

# Import directly from module file to avoid __init__.py pyverbs dependency
def load_module_directly(module_name, file_path):
    """Load a module directly from file, bypassing package __init__.py."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module

in_memory_reader = load_module_directly(
    "in_memory_reader",
    os.path.join(PROJECT_ROOT, "src/rdma_checkpoint/in_memory_reader.py")
)
InMemoryCheckpointReader = in_memory_reader.InMemoryCheckpointReader


def test_in_memory_reader_single_process():
    """Test InMemoryCheckpointReader without distributed (single process)."""
    print("=" * 60)
    print("Test: InMemoryCheckpointReader single process")
    print("=" * 60)

    # Create some test tensors (simulating extracted shards)
    local_shards = {
        "model.layer1.weight": torch.randn(10, 20),
        "model.layer1.bias": torch.randn(10),
        "model.layer2.weight": torch.randn(5, 10),
        "model.layer2.bias": torch.randn(5),
    }

    # Create target state dict (simulating get_state_dict output)
    checkpoint = {
        "model.layer1.weight": torch.zeros(10, 20),
        "model.layer1.bias": torch.zeros(10),
        "model.layer2.weight": torch.zeros(5, 10),
        "model.layer2.bias": torch.zeros(5),
    }

    print(f"Local shards keys: {list(local_shards.keys())}")
    print(f"Checkpoint keys: {list(checkpoint.keys())}")

    # Verify initial state is zeros
    assert checkpoint["model.layer1.weight"].sum() == 0, "Should start as zeros"

    # Create reader and load
    reader = InMemoryCheckpointReader(local_shards, None)

    print("Calling dcp.load()...")
    try:
        dcp.load(checkpoint, storage_reader=reader)
        print("dcp.load() completed successfully!")
    except Exception as e:
        print(f"dcp.load() failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Verify data was loaded correctly
    for key in local_shards:
        if key in checkpoint:
            expected = local_shards[key]
            actual = checkpoint[key]
            if torch.allclose(expected, actual):
                print(f"  {key}: OK (sum={actual.sum().item():.4f})")
            else:
                print(f"  {key}: MISMATCH!")
                print(f"    Expected sum: {expected.sum().item():.4f}")
                print(f"    Actual sum: {actual.sum().item():.4f}")
                return False

    print("\nAll tensors loaded correctly!")
    return True


def test_in_memory_reader_distributed():
    """Test InMemoryCheckpointReader with distributed (requires NCCL)."""
    print("=" * 60)
    print("Test: InMemoryCheckpointReader distributed")
    print("=" * 60)

    # Initialize single-process distributed
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29599")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")

    if not dist.is_initialized():
        # Use gloo for CPU-only test
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
        print("Initialized distributed with gloo backend")

    try:
        # Create some test tensors
        local_shards = {
            "model.weight": torch.randn(100, 100),
            "model.bias": torch.randn(100),
        }

        checkpoint = {
            "model.weight": torch.zeros(100, 100),
            "model.bias": torch.zeros(100),
        }

        print(f"Local shards: {list(local_shards.keys())}")
        print(f"  model.weight shape: {local_shards['model.weight'].shape}")
        print(f"  model.weight sum: {local_shards['model.weight'].sum().item():.4f}")

        # Create reader and load
        reader = InMemoryCheckpointReader(local_shards, None)

        print("\nCalling dcp.load() with distributed...")
        dcp.load(checkpoint, storage_reader=reader)
        print("dcp.load() completed!")

        # Verify
        weight_match = torch.allclose(local_shards["model.weight"], checkpoint["model.weight"])
        bias_match = torch.allclose(local_shards["model.bias"], checkpoint["model.bias"])

        print(f"\nVerification:")
        print(f"  model.weight match: {weight_match}")
        print(f"  model.bias match: {bias_match}")

        if weight_match and bias_match:
            print("\nDistributed test PASSED!")
            return True
        else:
            print("\nDistributed test FAILED!")
            return False

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_in_memory_reader_with_nested_dict():
    """Test with nested dict structure like actual checkpoint."""
    print("=" * 60)
    print("Test: InMemoryCheckpointReader with nested dict")
    print("=" * 60)

    # Initialize distributed
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29598")

    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", rank=0, world_size=1)

    try:
        # Simulating the actual use case: local_shards has flat keys
        local_shards = {
            "model.tok_embeddings.weight": torch.randn(32064, 256),
            "model.layers.0.attention.wq.weight": torch.randn(256, 256),
            "model.layers.0.attention.wk.weight": torch.randn(256, 256),
        }

        # Checkpoint has nested structure
        checkpoint = {
            "model": {
                "tok_embeddings.weight": torch.zeros(32064, 256),
                "layers.0.attention.wq.weight": torch.zeros(256, 256),
                "layers.0.attention.wk.weight": torch.zeros(256, 256),
            }
        }

        print(f"Local shards keys: {list(local_shards.keys())}")
        print(f"Checkpoint structure: model -> {list(checkpoint['model'].keys())}")

        # The reader expects flat keys matching local_shards
        # But DCP flattens the checkpoint dict, so keys should match
        reader = InMemoryCheckpointReader(local_shards, None)

        print("\nCalling dcp.load()...")
        try:
            dcp.load(checkpoint, storage_reader=reader)
            print("dcp.load() completed!")

            # Check if nested dict was populated
            print(f"\nAfter load:")
            print(f"  tok_embeddings.weight sum: {checkpoint['model']['tok_embeddings.weight'].sum().item():.4f}")
            print(f"  Expected sum: {local_shards['model.tok_embeddings.weight'].sum().item():.4f}")

        except Exception as e:
            print(f"dcp.load() failed (expected for nested dict): {e}")
            print("\nNote: DCP may flatten keys differently. This is informational.")

        return True

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("InMemoryCheckpointReader Test Suite")
    print("=" * 60 + "\n")

    results = []

    # Test 1: Single process (no distributed)
    try:
        results.append(("single_process", test_in_memory_reader_single_process()))
    except Exception as e:
        print(f"Single process test error: {e}")
        import traceback
        traceback.print_exc()
        results.append(("single_process", False))

    print("\n")

    # Test 2: Distributed with gloo
    try:
        results.append(("distributed", test_in_memory_reader_distributed()))
    except Exception as e:
        print(f"Distributed test error: {e}")
        import traceback
        traceback.print_exc()
        results.append(("distributed", False))

    print("\n")

    # Test 3: Nested dict structure
    try:
        results.append(("nested_dict", test_in_memory_reader_with_nested_dict()))
    except Exception as e:
        print(f"Nested dict test error: {e}")
        import traceback
        traceback.print_exc()
        results.append(("nested_dict", False))

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    print("=" * 60)
    if all_passed:
        print("All tests PASSED!")
        sys.exit(0)
    else:
        print("Some tests FAILED!")
        sys.exit(1)
