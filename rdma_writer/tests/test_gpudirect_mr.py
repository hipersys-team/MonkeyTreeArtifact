#!/usr/bin/env python3
"""Diagnostic test for GPUDirect RDMA memory registration.

Tests different memory allocation strategies to find what works with nvidia-peermem.
"""

import torch
import os


def test_pytorch_tensor_mr():
    """Test MR registration with PyTorch tensor memory."""
    from pyverbs.pd import PD
    from pyverbs.mr import MR
    from pyverbs.device import Context
    from pyverbs.enums import IBV_ACCESS_LOCAL_WRITE

    device_name = os.environ.get("RDMA_DEVICE", "mlx5_0")

    print(f"=== Testing PyTorch Tensor MR Registration ===")
    print(f"RDMA device: {device_name}")

    # Create RDMA context and PD
    ctx = Context(name=device_name)
    pd = PD(ctx)

    # Test 1: Small tensor
    print("\n[Test 1] Small tensor (4KB)...")
    tensor = torch.randn(1024, device='cuda')  # 4KB
    ptr = tensor.data_ptr()
    size = tensor.numel() * tensor.element_size()
    print(f"  Tensor: {tensor.shape}, {tensor.dtype}, ptr=0x{ptr:x}, size={size}")

    try:
        mr = MR(pd, length=size, access=IBV_ACCESS_LOCAL_WRITE, address=ptr)
        print(f"  ✓ MR registered: lkey={mr.lkey}, rkey={mr.rkey}")
        del mr
    except Exception as e:
        print(f"  ✗ MR registration failed: {e}")

    # Test 2: Larger tensor
    print("\n[Test 2] Larger tensor (4MB)...")
    tensor = torch.randn(1024 * 1024, device='cuda')  # 4MB
    ptr = tensor.data_ptr()
    size = tensor.numel() * tensor.element_size()
    print(f"  Tensor: {tensor.shape}, {tensor.dtype}, ptr=0x{ptr:x}, size={size}")

    try:
        mr = MR(pd, length=size, access=IBV_ACCESS_LOCAL_WRITE, address=ptr)
        print(f"  ✓ MR registered: lkey={mr.lkey}, rkey={mr.rkey}")
        del mr
    except Exception as e:
        print(f"  ✗ MR registration failed: {e}")

    # Test 3: Tensor with caching allocator disabled
    print("\n[Test 3] Tensor with empty cache...")
    torch.cuda.empty_cache()
    tensor = torch.randn(1024 * 1024, device='cuda')  # 4MB fresh
    ptr = tensor.data_ptr()
    size = tensor.numel() * tensor.element_size()
    print(f"  Tensor: {tensor.shape}, {tensor.dtype}, ptr=0x{ptr:x}, size={size}")

    try:
        mr = MR(pd, length=size, access=IBV_ACCESS_LOCAL_WRITE, address=ptr)
        print(f"  ✓ MR registered: lkey={mr.lkey}, rkey={mr.rkey}")
        del mr
    except Exception as e:
        print(f"  ✗ MR registration failed: {e}")

    # Test 4: Using cuda-python cuMemAlloc
    print("\n[Test 4] CUDA driver API cuMemAlloc...")
    try:
        from cuda import cuda

        err, = cuda.cuInit(0)
        assert err == cuda.CUresult.CUDA_SUCCESS, f"cuInit failed: {err}"

        err, ctx_cuda = cuda.cuCtxGetCurrent()
        if ctx_cuda is None or err != cuda.CUresult.CUDA_SUCCESS:
            err, device = cuda.cuDeviceGet(0)
            err, ctx_cuda = cuda.cuCtxCreate(0, device)

        alloc_size = 4 * 1024 * 1024  # 4MB
        err, dptr = cuda.cuMemAlloc(alloc_size)
        assert err == cuda.CUresult.CUDA_SUCCESS, f"cuMemAlloc failed: {err}"

        ptr = int(dptr)
        print(f"  cuMemAlloc: ptr=0x{ptr:x}, size={alloc_size}")

        try:
            mr = MR(pd, length=alloc_size, access=IBV_ACCESS_LOCAL_WRITE, address=ptr)
            print(f"  ✓ MR registered: lkey={mr.lkey}, rkey={mr.rkey}")
            del mr
        except Exception as e:
            print(f"  ✗ MR registration failed: {e}")

        cuda.cuMemFree(dptr)

    except ImportError:
        print("  ✗ cuda-python not installed, skipping")
    except Exception as e:
        print(f"  ✗ CUDA driver API test failed: {e}")

    # Test 5: Page-aligned allocation
    print("\n[Test 5] Page-aligned tensor (2MB aligned)...")
    # Allocate extra to ensure we can get aligned address
    big_tensor = torch.randn(1024 * 1024 * 2, device='cuda')  # 8MB
    base_ptr = big_tensor.data_ptr()
    alignment = 2 * 1024 * 1024  # 2MB page
    aligned_ptr = ((base_ptr + alignment - 1) // alignment) * alignment
    offset = aligned_ptr - base_ptr

    # Create view at aligned offset
    aligned_size = 4 * 1024 * 1024  # 4MB
    print(f"  Base ptr: 0x{base_ptr:x}, aligned ptr: 0x{aligned_ptr:x}, offset: {offset}")

    try:
        mr = MR(pd, length=aligned_size, access=IBV_ACCESS_LOCAL_WRITE, address=aligned_ptr)
        print(f"  ✓ MR registered: lkey={mr.lkey}, rkey={mr.rkey}")
        del mr
    except Exception as e:
        print(f"  ✗ MR registration failed: {e}")

    print("\n=== Done ===")


def test_actual_rdma_write():
    """Test actual RDMA write with GPU memory (requires server)."""
    print("\n=== Testing Actual RDMA Write ===")
    print("This test requires a server running.")
    print("Skipping for now - run the migration test instead.")


if __name__ == "__main__":
    # Check nvidia-peermem
    with open('/proc/modules', 'r') as f:
        modules = f.read()
    if 'nvidia_peermem' not in modules:
        print("WARNING: nvidia_peermem module not loaded!")
        print("Load with: sudo modprobe nvidia_peermem")
    else:
        print("✓ nvidia_peermem module is loaded")

    print()
    test_pytorch_tensor_mr()
