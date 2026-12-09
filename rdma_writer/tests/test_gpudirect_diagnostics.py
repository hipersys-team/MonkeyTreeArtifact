"""Diagnostic tests for GPU Direct RDMA availability.

These tests check each prerequisite independently and provide clear feedback
about why GPU Direct RDMA may not be available.

Run all tests:
    pytest tests/test_gpudirect_diagnostics.py -v

Run a specific test:
    pytest tests/test_gpudirect_diagnostics.py::test_dmabuf_support -v
"""

import subprocess
import pytest


def _cuda_available() -> bool:
    """Helper to check if CUDA is available for skipif decorators."""
    try:
        from cuda import cuda
        err, = cuda.cuInit(0)
        return err == cuda.CUresult.CUDA_SUCCESS
    except Exception:
        return False


def _gpudirect_available() -> bool:
    """Helper to check if GPU Direct RDMA is available."""
    try:
        from rdma_checkpoint.pyverbs_transport import check_gpudirect_support
        import rdma_checkpoint.pyverbs_transport as transport
        transport._gpudirect_supported = None
        return check_gpudirect_support()
    except Exception:
        return False


class TestGPUDirectPrerequisites:
    """Diagnostic tests for GPU Direct RDMA prerequisites."""

    def test_cuda_python_installed(self):
        """Check if cuda-python package is installed and importable."""
        try:
            from cuda import cuda
            print(f"\n  cuda-python: INSTALLED")

            # Try to get version info if available
            try:
                import cuda as cuda_module
                if hasattr(cuda_module, "__version__"):
                    print(f"  Version: {cuda_module.__version__}")
            except Exception:
                pass

        except ImportError as e:
            pytest.fail(
                f"cuda-python package is NOT installed.\n"
                f"Import error: {e}\n"
                f"Install with: pip install cuda-python"
            )

    def test_cuda_init(self):
        """Check if CUDA runtime can be initialized."""
        try:
            from cuda import cuda
        except ImportError:
            pytest.skip("cuda-python not installed")

        err, = cuda.cuInit(0)

        if err == cuda.CUresult.CUDA_SUCCESS:
            print(f"\n  CUDA initialization: SUCCESS")

            # Get driver version
            err_ver, version = cuda.cuDriverGetVersion()
            if err_ver == cuda.CUresult.CUDA_SUCCESS:
                major = version // 1000
                minor = (version % 1000) // 10
                print(f"  CUDA driver version: {major}.{minor}")
        else:
            pytest.fail(
                f"CUDA initialization FAILED.\n"
                f"Error: {err}\n"
                f"Possible causes:\n"
                f"  - No NVIDIA GPU present\n"
                f"  - NVIDIA driver not installed\n"
                f"  - Driver/CUDA version mismatch"
            )

    def test_gpu_device_present(self):
        """Check if a GPU device is present and accessible."""
        try:
            from cuda import cuda
        except ImportError:
            pytest.skip("cuda-python not installed")

        # Initialize CUDA first
        err, = cuda.cuInit(0)
        if err != cuda.CUresult.CUDA_SUCCESS:
            pytest.skip(f"CUDA init failed: {err}")

        # Get device count
        err, count = cuda.cuDeviceGetCount()
        if err != cuda.CUresult.CUDA_SUCCESS:
            pytest.fail(f"cuDeviceGetCount failed: {err}")

        print(f"\n  GPU device count: {count}")

        if count == 0:
            pytest.fail(
                "No GPU devices found.\n"
                "Ensure NVIDIA GPU is installed and driver is loaded."
            )

        # Get device 0
        err, device = cuda.cuDeviceGet(0)
        if err != cuda.CUresult.CUDA_SUCCESS:
            pytest.fail(f"cuDeviceGet(0) failed: {err}")

        # Get device name
        err, name = cuda.cuDeviceGetName(256, device)
        if err == cuda.CUresult.CUDA_SUCCESS:
            # name is bytes, decode it
            if isinstance(name, bytes):
                name = name.decode("utf-8").rstrip("\x00")
            print(f"  GPU 0: {name}")

        # Get compute capability
        err, major = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            device,
        )
        err2, minor = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            device,
        )
        if err == cuda.CUresult.CUDA_SUCCESS and err2 == cuda.CUresult.CUDA_SUCCESS:
            print(f"  Compute capability: {major}.{minor}")
            if major < 6:
                print(f"  WARNING: GPU Direct RDMA requires Pascal (6.x) or newer")

    def test_dmabuf_support(self):
        """Check if the GPU supports DMA-BUF (informational only).

        Note: The current implementation uses nvidia-peermem instead of DMA-BUF,
        so this test is informational only and won't fail if DMA-BUF is unavailable.
        """
        try:
            from cuda import cuda
        except ImportError:
            pytest.skip("cuda-python not installed")

        # Initialize CUDA
        err, = cuda.cuInit(0)
        if err != cuda.CUresult.CUDA_SUCCESS:
            pytest.skip(f"CUDA init failed: {err}")

        # Get device
        err, device = cuda.cuDeviceGet(0)
        if err != cuda.CUresult.CUDA_SUCCESS:
            pytest.skip(f"cuDeviceGet failed: {err}")

        # Check for DMA-BUF support attribute
        try:
            attr = cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED
        except AttributeError:
            pytest.skip(
                "CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED not found.\n"
                "This attribute requires CUDA 11.7+."
            )

        err, supported = cuda.cuDeviceGetAttribute(attr, device)

        if err != cuda.CUresult.CUDA_SUCCESS:
            pytest.skip(f"cuDeviceGetAttribute failed: {err}")

        print(f"\n  DMA-BUF support attribute: {supported}")

        if supported == 1:
            print("  GPU supports DMA-BUF for GPU Direct RDMA")
        else:
            # DMA-BUF not supported, but nvidia-peermem path is used instead
            print("  GPU does NOT support DMA-BUF (this is OK, nvidia-peermem is used instead)")

    def test_nvidia_peermem_loaded(self):
        """Check if nvidia-peermem kernel module is loaded."""
        # Check using lsmod
        try:
            result = subprocess.run(
                ["lsmod"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            modules = result.stdout
        except (subprocess.SubprocessError, FileNotFoundError) as e:
            pytest.skip(f"Could not run lsmod: {e}")

        # Look for nvidia_peermem (might also be nv_peer_mem in older versions)
        peermem_loaded = False
        module_name = None

        for line in modules.splitlines():
            if "nvidia_peermem" in line or "nv_peer_mem" in line:
                peermem_loaded = True
                module_name = line.split()[0]
                break

        print(f"\n  Loaded NVIDIA modules:")
        for line in modules.splitlines():
            if "nvidia" in line.lower():
                print(f"    {line}")

        if peermem_loaded:
            print(f"\n  nvidia-peermem: LOADED ({module_name})")
        else:
            # Check if module exists but not loaded
            try:
                modinfo = subprocess.run(
                    ["modinfo", "nvidia_peermem"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                module_exists = modinfo.returncode == 0
            except (subprocess.SubprocessError, FileNotFoundError):
                module_exists = False

            if module_exists:
                pytest.fail(
                    "nvidia-peermem module EXISTS but is NOT loaded.\n"
                    "Load with: sudo modprobe nvidia_peermem\n"
                    "For persistent loading, add to /etc/modules-load.d/"
                )
            else:
                pytest.fail(
                    "nvidia-peermem module is NOT installed.\n"
                    "This module enables GPU-NIC direct memory access.\n"
                    "Install options:\n"
                    "  - Install nvidia-peermem package (CUDA 11.4+)\n"
                    "  - Or build nv_peer_memory from source:\n"
                    "    https://github.com/Mellanox/nv_peer_memory"
                )

    def test_pyverbs_dmabufmr(self):
        """Check if pyverbs DmaBufMR class is available (informational only).

        Note: The current implementation uses nvidia-peermem instead of DmaBufMR,
        so this test is informational only.
        """
        try:
            from pyverbs.mr import DmaBufMR
            print(f"\n  pyverbs DmaBufMR: AVAILABLE")

            # Try to inspect the class (may fail on Cython classes)
            try:
                import inspect
                sig = inspect.signature(DmaBufMR.__init__)
                params = list(sig.parameters.keys())
                print(f"  Constructor params: {params}")
            except (ValueError, TypeError):
                # inspect.signature fails on some Cython builtin methods
                print("  (Could not inspect constructor signature)")

        except ImportError as e:
            # DmaBufMR not available, but this is OK since we use nvidia-peermem
            print(f"\n  pyverbs DmaBufMR: NOT AVAILABLE (this is OK, nvidia-peermem is used instead)")
            print(f"  Import error: {e}")

    def test_full_gpudirect_check(self):
        """Run the actual check_gpudirect_support() function."""
        try:
            from rdma_checkpoint.pyverbs_transport import check_gpudirect_support
        except ImportError as e:
            pytest.skip(f"Could not import pyverbs_transport: {e}")

        # Reset the cached value to force a fresh check
        import rdma_checkpoint.pyverbs_transport as transport
        transport._gpudirect_supported = None

        result = check_gpudirect_support()

        print(f"\n  check_gpudirect_support() returned: {result}")

        if result:
            print("  GPU Direct RDMA is FULLY SUPPORTED")
        else:
            pytest.fail(
                "check_gpudirect_support() returned False.\n"
                "Run individual tests above to identify the specific issue:\n"
                "  pytest tests/test_gpudirect_diagnostics.py -v"
            )


class TestGPUDirectIntegration:
    """Integration tests that require all prerequisites to be met."""

    @pytest.mark.skipif(
        not _cuda_available(),
        reason="CUDA not available",
    )
    def test_cuda_memory_allocation(self):
        """Test basic CUDA memory allocation."""
        from cuda import cuda

        err, = cuda.cuInit(0)
        assert err == cuda.CUresult.CUDA_SUCCESS

        err, ctx = cuda.cuCtxCreate(0, 0)
        if err != cuda.CUresult.CUDA_SUCCESS:
            pytest.skip(f"Could not create CUDA context: {err}")

        try:
            # Allocate 1MB of GPU memory
            size = 1024 * 1024
            err, ptr = cuda.cuMemAlloc(size)

            if err == cuda.CUresult.CUDA_SUCCESS:
                print(f"\n  Allocated {size} bytes at GPU ptr: 0x{int(ptr):x}")
                cuda.cuMemFree(ptr)
                print("  Memory freed successfully")
            else:
                pytest.fail(f"cuMemAlloc failed: {err}")
        finally:
            cuda.cuCtxDestroy(ctx)


if __name__ == "__main__":
    # Allow running directly with python
    pytest.main([__file__, "-v", "-s"])
