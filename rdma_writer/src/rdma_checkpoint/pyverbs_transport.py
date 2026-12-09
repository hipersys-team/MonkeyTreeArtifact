"""Pyverbs-based RDMA transport layer.

This module provides a transport abstraction over pyverbs (rdma-core) for
RDMA-based checkpoint transfer. It handles connection management, memory
registration, and send/receive operations using RDMA CM and verbs APIs.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import socket
from typing import Optional, Callable, Any, TYPE_CHECKING
from dataclasses import dataclass, field

if TYPE_CHECKING:
    import torch

from pyverbs.cmid import CMID, AddrInfo
from pyverbs.qp import QPInitAttr, QPCap
from pyverbs.cq import CQ
from pyverbs.mr import MR
from pyverbs.enums import (
    IBV_QPT_RC,
    IBV_ACCESS_LOCAL_WRITE,
    IBV_ACCESS_REMOTE_WRITE,
    IBV_ACCESS_REMOTE_READ,
)
from pyverbs.addr import AH
import pyverbs.cm_enums as ce

logger = logging.getLogger(__name__)

# GPU Direct RDMA support
_gpudirect_supported: Optional[bool] = None

# ctypes wrapper for rdma_post_write with wr_id support
# The system pyverbs doesn't expose wr_id parameter, so we call librdmacm directly
_librdmacm = None

def _get_librdmacm():
    """Lazy-load librdmacm for direct calls."""
    global _librdmacm
    if _librdmacm is None:
        _librdmacm = ctypes.CDLL("librdmacm.so.1", use_errno=True)
        # int rdma_post_write(struct rdma_cm_id *id, void *context,
        #                     void *addr, size_t length, struct ibv_mr *mr,
        #                     int flags, uint64_t remote_addr, uint32_t rkey)
        _librdmacm.rdma_post_write.argtypes = [
            ctypes.c_void_p,  # rdma_cm_id *id
            ctypes.c_void_p,  # void *context (becomes wr_id)
            ctypes.c_void_p,  # void *addr
            ctypes.c_size_t,  # size_t length
            ctypes.c_void_p,  # struct ibv_mr *mr
            ctypes.c_int,     # int flags
            ctypes.c_uint64,  # uint64_t remote_addr
            ctypes.c_uint32,  # uint32_t rkey
        ]
        _librdmacm.rdma_post_write.restype = ctypes.c_int
    return _librdmacm


def _post_write_with_wr_id(cmid: CMID, mr: MR, length: int, remote_addr: int,
                           rkey: int, wr_id: int, flags: int = 0) -> None:
    """Post RDMA write with custom wr_id for completion tracking.

    This function calls librdmacm directly to support wr_id, which the
    pyverbs CMID.post_write() doesn't expose.

    Args:
        cmid: The CMID object
        mr: Memory region for local buffer
        length: Length of data to write
        remote_addr: Remote memory address
        rkey: Remote memory region key
        wr_id: User-defined work request ID returned in completions
        flags: Send flags (default 0)

    Raises:
        RuntimeError: If the post fails
    """
    lib = _get_librdmacm()

    # Get internal pointers from pyverbs objects
    # cmid.id is the rdma_cm_id pointer (stored as _id in the Cython class)
    # We need to access it via ctypes since it's not exposed
    cmid_ptr = ctypes.c_void_p.from_buffer(
        ctypes.c_char * ctypes.sizeof(ctypes.c_void_p)
    ).value

    # Actually, pyverbs objects store the pointer in a way that's not directly
    # accessible via ctypes. Let's try a different approach - use the id attribute
    # if it exists, or we need to call through the normal API.

    # The pyverbs CMID stores the rdma_cm_id pointer internally. We can try to
    # access it through the object's __dict__ or use memoryview tricks.
    # However, this is fragile and may break with pyverbs version changes.

    # Alternative: Check if the CMID has a method to get the raw pointer
    # For now, let's raise an error if post_write_with_id isn't available
    # and fall back to the blocking behavior
    if hasattr(cmid, 'post_write_with_id'):
        # Use the patched pyverbs method if available
        cmid.post_write_with_id(mr, length, remote_addr, rkey, wr_id, flags)
    else:
        # Fallback: use regular post_write (wr_id will be 0/NULL)
        # This means we can't do out-of-order cleanup, but it still works
        logger.warning(
            "pyverbs CMID lacks post_write_with_id - using post_write without wr_id. "
            "For optimal pipelining, rebuild pyverbs from pyvb/ sources."
        )
        cmid.post_write(mr, length, remote_addr, rkey, flags)
        # Store wr_id mapping externally if needed
        return wr_id  # Return wr_id so caller knows what was used


def check_gpudirect_support() -> bool:
    """Check if GPU Direct RDMA is supported via nvidia-peermem.

    Checks for:
    1. CUDA available and GPU present
    2. nvidia-peermem kernel module loaded

    Returns:
        True if GPU Direct RDMA via nvidia-peermem is supported.
    """
    global _gpudirect_supported
    if _gpudirect_supported is not None:
        return _gpudirect_supported

    # Check nvidia-peermem kernel module
    try:
        with open('/proc/modules', 'r') as f:
            modules = f.read()
        if 'nvidia_peermem' not in modules and 'nv_peer_mem' not in modules:
            logger.info("GPU Direct unavailable: nvidia-peermem module not loaded")
            _gpudirect_supported = False
            return False
    except Exception as e:
        logger.info(f"GPU Direct unavailable: could not check kernel modules: {e}")
        _gpudirect_supported = False
        return False

    # Check CUDA is available
    try:
        import torch
        if not torch.cuda.is_available():
            logger.info("GPU Direct unavailable: torch.cuda.is_available() returned False")
            _gpudirect_supported = False
            return False
        _gpudirect_supported = True
        logger.info("GPU Direct RDMA (nvidia-peermem) is supported")
        return True
    except ImportError:
        logger.info("GPU Direct unavailable: PyTorch not installed")
        _gpudirect_supported = False
        return False


# Default configuration
DEFAULT_CQ_SIZE = 512
DEFAULT_MAX_SEND_WR = 256
DEFAULT_MAX_RECV_WR = 256
DEFAULT_MAX_SGE = 1
DEFAULT_MSG_SIZE = 1024 * 1024  # 1MB default message buffer
MIN_WRITE_MR_SIZE = 4 * 1024 * 1024  # 4MB minimum to avoid frequent reallocations

# Maximum RDMA work request size - limited by:
# 1. nvidia-peermem issues with very large MRs
# 2. RDMA work request length field is 32-bit in hardware
# 3. Driver/provider-specific constraints (2GB-1 still fails on some hardware)
# Using 1GB as a conservative limit that works reliably
MAX_RDMA_CHUNK_SIZE = 1 * 1024 * 1024 * 1024  # 1GB (conservative safe limit)

# GPU Direct chunk size configuration
# nvidia-peermem can silently fail to map very large single MR registrations,
# causing the NIC to read zeros. Chunking into smaller MRs fixes this.
_env_chunk_size = os.environ.get("RDMA_GPUDIRECT_CHUNK_SIZE")
if _env_chunk_size:
    _requested_size = int(_env_chunk_size)
    if _requested_size > MAX_RDMA_CHUNK_SIZE:
        logger.warning(
            f"RDMA_GPUDIRECT_CHUNK_SIZE={_requested_size} exceeds max {MAX_RDMA_CHUNK_SIZE}, "
            f"clamping to max (RDMA work request length is 32-bit)"
        )
        GPU_DIRECT_CHUNK_SIZE = MAX_RDMA_CHUNK_SIZE
    else:
        GPU_DIRECT_CHUNK_SIZE = _requested_size
else:
    GPU_DIRECT_CHUNK_SIZE = 64 * 1024 * 1024  # 64MB default


@dataclass
class TransportConfig:
    """Configuration for RDMA transport."""

    cq_size: int = DEFAULT_CQ_SIZE
    max_send_wr: int = DEFAULT_MAX_SEND_WR
    max_recv_wr: int = DEFAULT_MAX_RECV_WR
    max_sge: int = DEFAULT_MAX_SGE
    max_inline_data: int = 0
    device_name: str | None = None  # e.g., "mlx5_0"
    gid_index: int = 0              # GID index (usually 0 for RoCEv2)

    def __post_init__(self):
        """Allow environment variable overrides."""
        if self.device_name is None:
            self.device_name = os.environ.get("RDMA_DEVICE")
        if self.gid_index == 0:
            gid_env = os.environ.get("RDMA_GID_INDEX")
            if gid_env is not None:
                self.gid_index = int(gid_env)


def create_qp_init_attr(config: TransportConfig | None = None) -> QPInitAttr:
    """Create QP initialization attributes for RDMA CM.

    Args:
        config: Transport configuration, uses defaults if None

    Returns:
        QPInitAttr suitable for RDMA CM connection
    """
    if config is None:
        config = TransportConfig()

    cap = QPCap(
        max_send_wr=config.max_send_wr,
        max_recv_wr=config.max_recv_wr,
        max_send_sge=config.max_sge,
        max_recv_sge=config.max_sge,
        max_inline_data=config.max_inline_data,
    )

    return QPInitAttr(
        qp_type=IBV_QPT_RC,
        cap=cap,
    )


class PyverbsConnection:
    """
    RDMA connection wrapper using pyverbs CMID.

    Provides async-compatible send/recv operations over RDMA.
    Handles memory registration, work request posting, and CQ polling.

    Uses TCP side channel for control messages to avoid thread pool exhaustion
    from CQ polling. RDMA Write is used for bulk data transfer (one-sided, no
    CQ polling on server).
    """

    def __init__(self, cmid: CMID, is_server: bool = False, tcp_socket: socket.socket | None = None):
        """
        Initialize connection from an established CMID.

        Args:
            cmid: Connected CMID (either from accept() or connect())
            is_server: True if this is a server-side connection
            tcp_socket: TCP socket for control messages (non-blocking)
        """
        self.cmid = cmid
        self.is_server = is_server
        self._tcp_socket = tcp_socket
        self._closed = False

        # Registered memory regions for reuse
        self._send_mr: MR | None = None
        self._recv_mr: MR | None = None

        # RDMA Write support
        self._remote_mr_info: Optional[Any] = None  # MRInfo from protocol
        self._write_mr: MR | None = None

        # Pre-registered staging MR for zero-copy RDMA writes
        self._staging_mr: MR | None = None
        self._staging_addr: int = 0
        self._staging_size: int = 0

        # GPU Direct: track pending MRs in FIFO order for completion cleanup
        # RC QP guarantees completions arrive in posting order, so list works safely
        self._pending_gpu_mrs: list[MR] = []

    # -------------------------------------------------------------------------
    # TCP Control Channel Methods (truly non-blocking, no thread pool)
    # -------------------------------------------------------------------------

    async def send_control(self, data: bytes) -> None:
        """Send control message over TCP (truly non-blocking).

        Uses asyncio's sock_sendall which integrates with the event loop
        via select/epoll, not the thread pool.
        """
        if self._tcp_socket is None:
            raise RuntimeError("TCP socket not available")
        loop = asyncio.get_event_loop()
        await loop.sock_sendall(self._tcp_socket, data)

    async def recv_control(self, size: int) -> bytes:
        """Receive control message over TCP (truly non-blocking).

        Uses asyncio's sock_recv which integrates with the event loop
        via select/epoll, not the thread pool.
        """
        if self._tcp_socket is None:
            raise RuntimeError("TCP socket not available")
        loop = asyncio.get_event_loop()
        data = b""
        while len(data) < size:
            chunk = await loop.sock_recv(self._tcp_socket, size - len(data))
            if not chunk:
                raise ConnectionError("TCP connection closed")
            data += chunk
        return data

    async def recv_control_message(self) -> tuple[Any, bytes]:
        """Receive a complete protocol message over TCP.

        Returns:
            Tuple of (MessageType, payload bytes)
        """
        from .protocol import HEADER_SIZE, unpack_header
        header = await self.recv_control(HEADER_SIZE)
        msg_type, length = unpack_header(header)
        payload = await self.recv_control(length) if length > 0 else b""
        return msg_type, payload

    async def send_control_message(self, msg_type: Any, payload: bytes) -> None:
        """Send a complete protocol message over TCP.

        Args:
            msg_type: MessageType enum value
            payload: Message payload bytes
        """
        from .protocol import pack_message
        header, _ = pack_message(msg_type, payload)
        await self.send_control(header + payload)

    def _ensure_send_mr(self, size: int) -> MR:
        """Ensure send MR is large enough, reallocating if needed."""
        if self._send_mr is None or self._send_mr.length < size:
            # Allocate new MR (pyverbs allocates internal buffer)
            self._send_mr = MR(
                self.cmid.pd,
                length=max(size, DEFAULT_MSG_SIZE),
                access=IBV_ACCESS_LOCAL_WRITE,
            )
        return self._send_mr

    def _ensure_recv_mr(self, size: int) -> MR:
        """Ensure recv MR is large enough, reallocating if needed."""
        if self._recv_mr is None or self._recv_mr.length < size:
            self._recv_mr = MR(
                self.cmid.pd,
                length=max(size, DEFAULT_MSG_SIZE),
                access=IBV_ACCESS_LOCAL_WRITE,
            )
        return self._recv_mr

    def _ensure_write_mr(self, size: int) -> MR:
        """Ensure write MR is large enough for RDMA Write operations.

        Pre-allocates a larger buffer (4MB minimum) to avoid frequent
        reallocations when chunk sizes vary.
        """
        if self._write_mr is None or self._write_mr.length < size:
            # Pre-allocate larger buffer to avoid frequent reallocations
            new_size = max(size, MIN_WRITE_MR_SIZE)
            self._write_mr = MR(
                self.cmid.pd,
                length=new_size,
                access=IBV_ACCESS_LOCAL_WRITE,
            )
        return self._write_mr

    def allocate_staging_mr(self, size: int) -> tuple[int, MR]:
        """Allocate pinned staging buffer with pre-registered MR.

        The staging buffer uses mmap + mlock for pinned memory that can be
        directly registered with RDMA. Data written to the returned address
        can be sent via RDMA without additional copies.

        Args:
            size: Size in bytes for the staging buffer

        Returns:
            Tuple of (buffer_address, MR) for direct RDMA writes
        """
        libc = ctypes.CDLL("libc.so.6", use_errno=True)

        # mmap flags
        PROT_READ, PROT_WRITE = 0x1, 0x2
        MAP_PRIVATE, MAP_ANONYMOUS, MAP_POPULATE = 0x02, 0x20, 0x08000

        mmap_func = libc.mmap
        mmap_func.restype = ctypes.c_void_p
        mmap_func.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                              ctypes.c_int, ctypes.c_int, ctypes.c_long]

        addr = mmap_func(None, size, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0)

        if addr == ctypes.c_void_p(-1).value:
            errno = ctypes.get_errno()
            raise OSError(errno, f"mmap failed: {os.strerror(errno)}")

        # Lock pages in memory (soft fail OK - still works without)
        libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(size))

        # Register as MR for RDMA
        mr = MR(self.cmid.pd, length=size, access=IBV_ACCESS_LOCAL_WRITE, address=addr)

        self._staging_mr = mr
        self._staging_addr = addr
        self._staging_size = size

        return addr, mr

    def post_rdma_write_from_staging(self, length: int, remote_offset: int) -> None:
        """Post RDMA Write directly from pre-registered staging MR.

        Data must already be written to staging buffer at offset 0.
        This method posts RDMA write without any memcpy - the NIC reads
        directly from the staging MR memory.

        Note: pyverbs CMID.post_write() does not support local offsets, so data
        must always be written to the beginning of the staging buffer. Callers
        must wait for completion before reusing the staging buffer.

        Args:
            length: Number of bytes to write
            remote_offset: Offset within remote memory region
        """
        if self._staging_mr is None:
            raise RuntimeError("Staging MR not allocated. Call allocate_staging_mr() first.")
        if self._remote_mr_info is None:
            raise RuntimeError("Remote MR info not set. Call set_remote_mr() first.")

        # Boundary validation for staging buffer
        if length > self._staging_size:
            raise ValueError(f"Staging buffer overflow: length={length}, "
                            f"buffer_size={self._staging_size}")

        end_offset = remote_offset + length
        if end_offset > self._remote_mr_info.size:
            raise ValueError(f"Remote buffer overflow: offset={remote_offset}, "
                            f"length={length}, buffer_size={self._remote_mr_info.size}")

        # Post RDMA write from staging MR - NO COPY!
        # pyverbs CMID.post_write() always reads from mr.buf (beginning of MR)
        self.cmid.post_write(
            mr=self._staging_mr,
            length=length,
            remote_addr=self._remote_mr_info.addr + remote_offset,
            rkey=self._remote_mr_info.rkey,
        )

    def set_remote_mr(self, mr_info: Any) -> None:
        """Set remote memory region info for RDMA Write operations.

        Args:
            mr_info: MRInfo object containing addr, rkey, size
        """
        self._remote_mr_info = mr_info

    def post_rdma_write(self, data: bytes | bytearray | memoryview, remote_offset: int, signaled: bool = True) -> None:
        """Post an RDMA Write work request.

        Args:
            data: Data to write to remote memory (bytes, bytearray, or memoryview)
            remote_offset: Offset within remote memory region
            signaled: Whether to generate a completion event

        Raises:
            RuntimeError: If remote MR info not set
            ValueError: If write would exceed buffer bounds
        """
        if self._remote_mr_info is None:
            raise RuntimeError("Remote MR info not set. Call set_remote_mr() first.")

        data_len = len(data)
        # Boundary validation - prevent writes past buffer end
        end_offset = remote_offset + data_len
        if end_offset > self._remote_mr_info.size:
            raise ValueError(
                f"RDMA Write would exceed buffer bounds: "
                f"offset={remote_offset}, data_size={data_len}, "
                f"buffer_size={self._remote_mr_info.size}"
            )

        mr = self._ensure_write_mr(data_len)
        # pyverbs MR.write() only accepts bytes, not memoryview
        if isinstance(data, memoryview):
            data = bytes(data)
        mr.write(data, data_len)

        # pyverbs CMID.post_write handles work request creation internally
        # flags=0 means signaled (CMID default behavior)
        self.cmid.post_write(
            mr=mr,
            length=len(data),
            remote_addr=self._remote_mr_info.addr + remote_offset,
            rkey=self._remote_mr_info.rkey,
        )

    def post_rdma_write_gpu_direct(
        self, tensor: "torch.Tensor", remote_offset: int = 0
    ) -> int:
        """Post RDMA Write directly from GPU memory via nvidia-peermem.

        Uses traditional nvidia-peermem path - registers GPU pointer directly
        with RDMA MR, kernel module handles peer memory mapping.

        For large tensors, chunks the transfer into smaller MRs that work
        reliably with nvidia-peermem. nvidia-peermem can silently fail to map
        very large single MR registrations (e.g., 4GB), causing the NIC to read
        zeros instead of actual data.

        Args:
            tensor: CUDA tensor to write (must be contiguous and on GPU)
            remote_offset: Offset within remote memory region

        Returns:
            Number of RDMA writes posted (for completion tracking)

        Raises:
            RuntimeError: If remote MR info not set
            ValueError: If tensor is not on CUDA or not contiguous
        """
        if self._remote_mr_info is None:
            raise RuntimeError("Remote MR info not set. Call set_remote_mr() first.")

        if not tensor.is_cuda:
            raise ValueError("Tensor must be on CUDA device for GPU Direct RDMA")
        if not tensor.is_contiguous():
            raise ValueError("Tensor must be contiguous for GPU Direct RDMA")

        gpu_ptr = tensor.data_ptr()
        total_size = tensor.numel() * tensor.element_size()

        # Validate bounds
        end_offset = remote_offset + total_size
        if end_offset > self._remote_mr_info.size:
            raise ValueError(
                f"RDMA Write would exceed buffer bounds: "
                f"offset={remote_offset}, data_size={total_size}, "
                f"buffer_size={self._remote_mr_info.size}"
            )

        # Chunk large tensors into smaller MR registrations
        # nvidia-peermem can silently fail to map very large single MR registrations
        bytes_remaining = total_size
        current_ptr = gpu_ptr
        current_remote_offset = remote_offset
        writes_posted = 0

        while bytes_remaining > 0:
            chunk_size = min(bytes_remaining, GPU_DIRECT_CHUNK_SIZE)

            # Register chunk of GPU memory directly with RDMA (nvidia-peermem intercepts)
            try:
                gpu_mr = MR(
                    self.cmid.pd,
                    length=chunk_size,
                    access=IBV_ACCESS_LOCAL_WRITE,
                    address=current_ptr,
                )
            except Exception as e:
                logger.error(f"GPU Direct MR registration failed: {e}")
                raise RuntimeError(f"Failed to register GPU memory for RDMA: {e}")

            # Verify MR was created with correct address
            if gpu_mr.buf != current_ptr:
                logger.warning(
                    f"GPU MR address mismatch: requested=0x{current_ptr:x}, got=0x{gpu_mr.buf:x}"
                )

            if total_size > GPU_DIRECT_CHUNK_SIZE:
                logger.debug(
                    f"GPU Direct chunk: ptr=0x{current_ptr:x}, size={chunk_size}, "
                    f"remote_offset={current_remote_offset}, chunk={writes_posted + 1}"
                )
            else:
                logger.debug(
                    f"GPU Direct MR: ptr=0x{current_ptr:x}, size={chunk_size}, mr.buf=0x{gpu_mr.buf:x}"
                )

            # Store MR in list for FIFO cleanup (RC QP guarantees completion order)
            self._pending_gpu_mrs.append(gpu_mr)

            # Post RDMA write using standard pyverbs (no custom wr_id needed)
            self.cmid.post_write(
                mr=gpu_mr,
                length=chunk_size,
                remote_addr=self._remote_mr_info.addr + current_remote_offset,
                rkey=self._remote_mr_info.rkey,
            )

            # Advance pointers
            current_ptr += chunk_size
            current_remote_offset += chunk_size
            bytes_remaining -= chunk_size
            writes_posted += 1

        # Log summary for chunked transfers
        if writes_posted > 1:
            logger.info(
                f"GPU Direct chunked: total_size={total_size}, chunks={writes_posted}, "
                f"chunk_size={GPU_DIRECT_CHUNK_SIZE}"
            )

        # CRITICAL: Wait for ALL chunks to complete before returning.
        # This prevents out-of-order completion race where a later tensor's
        # completions arrive first, causing premature MR deregistration.
        # Without this, _cleanup_gpu_mrs() uses FIFO order which doesn't
        # match actual completion order, leading to data corruption.
        self._wait_and_cleanup_gpu_mrs(writes_posted)

        # Return 0 since completions are already handled internally.
        # The writer tracks writes_posted but we've already polled them.
        return 0

    def post_rdma_write_gpu_direct_pipelined(
        self, tensor: "torch.Tensor", remote_offset: int = 0
    ) -> int:
        """Post GPU Direct write WITHOUT blocking. Returns write count.

        Unlike post_rdma_write_gpu_direct(), this method does NOT wait for
        completions. Caller must use poll_and_cleanup_gpu_writes() to handle
        completions and clean up MRs.

        This enables cross-tensor pipelining: post tensor B while tensor A's
        chunks are still in flight.

        Args:
            tensor: CUDA tensor to write (must be contiguous and on GPU)
            remote_offset: Offset within remote memory region

        Returns:
            Number of RDMA writes posted (caller must poll for this many)

        Raises:
            RuntimeError: If remote MR info not set
            ValueError: If tensor is not on CUDA or not contiguous
        """
        if self._remote_mr_info is None:
            raise RuntimeError("Remote MR info not set. Call set_remote_mr() first.")

        if not tensor.is_cuda:
            raise ValueError("Tensor must be on CUDA device for GPU Direct RDMA")
        if not tensor.is_contiguous():
            raise ValueError("Tensor must be contiguous for GPU Direct RDMA")

        gpu_ptr = tensor.data_ptr()
        total_size = tensor.numel() * tensor.element_size()

        # Validate bounds
        end_offset = remote_offset + total_size
        if end_offset > self._remote_mr_info.size:
            raise ValueError(
                f"RDMA Write would exceed buffer bounds: "
                f"offset={remote_offset}, data_size={total_size}, "
                f"buffer_size={self._remote_mr_info.size}"
            )

        # Chunk large tensors into smaller MR registrations
        bytes_remaining = total_size
        current_ptr = gpu_ptr
        current_remote_offset = remote_offset
        writes_posted = 0

        while bytes_remaining > 0:
            chunk_size = min(bytes_remaining, GPU_DIRECT_CHUNK_SIZE)

            # Register chunk of GPU memory directly with RDMA
            try:
                gpu_mr = MR(
                    self.cmid.pd,
                    length=chunk_size,
                    access=IBV_ACCESS_LOCAL_WRITE,
                    address=current_ptr,
                )
            except Exception as e:
                logger.error(f"GPU Direct MR registration failed: {e}")
                raise RuntimeError(f"Failed to register GPU memory for RDMA: {e}")

            # Store MR in list for FIFO cleanup (RC QP guarantees completion order)
            self._pending_gpu_mrs.append(gpu_mr)

            if total_size > GPU_DIRECT_CHUNK_SIZE:
                logger.debug(
                    f"GPU Direct pipelined chunk: ptr=0x{current_ptr:x}, size={chunk_size}, "
                    f"remote_offset={current_remote_offset}, chunk={writes_posted + 1}"
                )

            # Post RDMA write using standard pyverbs (no custom wr_id needed)
            self.cmid.post_write(
                mr=gpu_mr,
                length=chunk_size,
                remote_addr=self._remote_mr_info.addr + current_remote_offset,
                rkey=self._remote_mr_info.rkey,
            )

            # Advance pointers
            current_ptr += chunk_size
            current_remote_offset += chunk_size
            bytes_remaining -= chunk_size
            writes_posted += 1

        if writes_posted > 1:
            logger.info(
                f"GPU Direct pipelined: total_size={total_size}, chunks={writes_posted}, "
                f"chunk_size={GPU_DIRECT_CHUNK_SIZE}"
            )

        return writes_posted

    def drain_all_completions(self, gpu_count: int, regular_count: int, timeout_ms: int = 30000) -> tuple[int, int]:
        """Drain all completions from shared CQ, cleanup GPU MRs.

        Since we can't distinguish completion types from the shared send CQ,
        we drain everything together and clean up GPU MRs in FIFO order.
        RC QP ordering guarantees completions arrive in posting order, so
        FIFO cleanup is safe.

        Args:
            gpu_count: Number of GPU Direct write completions expected
            regular_count: Number of regular write completions expected
            timeout_ms: Timeout in milliseconds (default 30s for large transfers)

        Returns:
            Tuple of (gpu_completions, regular_completions) - always equals input counts on success

        Raises:
            TimeoutError: If timeout expires before all completions received
            RuntimeError: If any completion has error status
        """
        import time

        total_expected = gpu_count + regular_count
        if total_expected == 0:
            return (0, 0)

        completed = 0
        start = time.monotonic()
        timeout_sec = timeout_ms / 1000.0

        send_cq = getattr(self.cmid, 'send_cq', None)
        use_batch_poll = send_cq is not None and hasattr(send_cq, 'poll')

        while completed < total_expected:
            if use_batch_poll:
                try:
                    remaining = total_expected - completed
                    npolled, wc_list = send_cq.poll(remaining)
                    if npolled > 0:
                        for wc in wc_list[:npolled]:
                            if wc.status != 0:
                                self._pending_gpu_mrs.clear()
                                raise RuntimeError(f"RDMA Write failed: status {wc.status}")
                        completed += npolled
                        continue
                except RuntimeError:
                    raise
                except Exception:
                    use_batch_poll = False

            # Single completion fallback
            wc = self.cmid.get_send_comp()
            if wc is not None:
                if wc.status != 0:
                    self._pending_gpu_mrs.clear()
                    raise RuntimeError(f"RDMA Write failed: status {wc.status}")
                completed += 1
            elif time.monotonic() - start > timeout_sec:
                raise TimeoutError(
                    f"Completion drain timeout: got {completed}/{total_expected} after {timeout_ms}ms"
                )
            else:
                time.sleep(0.00001)  # 10us spin

        # Clean up all GPU MRs (we know all completed due to RC QP ordering)
        gpu_mrs_to_clean = min(gpu_count, len(self._pending_gpu_mrs))
        for _ in range(gpu_mrs_to_clean):
            self._pending_gpu_mrs.pop(0)

        return (gpu_count, regular_count)

    def poll_and_cleanup_gpu_writes(self, max_completions: int, timeout_ms: int = 0) -> int:
        """Poll completions and cleanup MRs in FIFO order. Non-blocking by default.

        RC QP guarantees completions arrive in the same order as work requests
        were posted, so FIFO cleanup (pop from front of list) is safe.

        Args:
            max_completions: Maximum number of completions to poll for
            timeout_ms: Timeout in milliseconds (0 = non-blocking, returns immediately)

        Returns:
            Number of completions polled

        Raises:
            RuntimeError: If any completion has error status
        """
        import time
        start = time.monotonic()
        timeout_sec = timeout_ms / 1000.0
        completed = 0

        send_cq = getattr(self.cmid, 'send_cq', None)
        use_batch_poll = send_cq is not None and hasattr(send_cq, 'poll')

        while completed < max_completions:
            if use_batch_poll:
                try:
                    npolled, wc_list = send_cq.poll(max_completions - completed)
                    if npolled > 0:
                        for wc in wc_list[:npolled]:
                            if wc.status != 0:
                                raise RuntimeError(f"RDMA Write failed: status {wc.status}")
                            # FIFO cleanup - remove oldest MR
                            if self._pending_gpu_mrs:
                                self._pending_gpu_mrs.pop(0)
                        completed += npolled
                        continue
                except RuntimeError:
                    raise
                except Exception:
                    use_batch_poll = False

            # Single completion fallback
            wc = self.cmid.get_send_comp()
            if wc is not None:
                if wc.status != 0:
                    raise RuntimeError(f"RDMA Write failed: status {wc.status}")
                # FIFO cleanup - remove oldest MR
                if self._pending_gpu_mrs:
                    self._pending_gpu_mrs.pop(0)
                completed += 1
            elif timeout_ms > 0 and time.monotonic() - start > timeout_sec:
                break
            else:
                break  # Non-blocking: return what we have

        return completed

    def poll_write_completions(self, count: int, timeout_ms: int = 5000) -> int:
        """Poll for RDMA Write completions.

        Uses batch CQ polling when the underlying CQ is accessible for
        improved efficiency. Falls back to single-completion polling
        via CMID if CQ is not directly accessible.

        Args:
            count: Maximum number of completions to poll for
            timeout_ms: Timeout in milliseconds

        Returns:
            Number of completions polled

        Raises:
            TimeoutError: If timeout expires before getting completions
            RuntimeError: If any completion has error status
        """
        import time
        start = time.monotonic()
        timeout_sec = timeout_ms / 1000.0
        completed = 0
        spin_count = 0
        SPIN_ITERATIONS = 1000  # Spin-poll before sleeping

        # Try batch polling via direct CQ access (more efficient)
        send_cq = getattr(self.cmid, 'send_cq', None)
        use_batch_poll = send_cq is not None and hasattr(send_cq, 'poll')

        while completed < count:
            if use_batch_poll:
                # Batch poll: request remaining completions at once
                try:
                    remaining = count - completed
                    npolled, wc_list = send_cq.poll(remaining)
                    if npolled > 0:
                        for wc in wc_list[:npolled]:
                            if wc.status != 0:
                                raise RuntimeError(f"RDMA Write failed with status {wc.status}")
                        completed += npolled
                        spin_count = 0
                        continue
                except RuntimeError:
                    raise  # Re-raise our own errors
                except Exception:
                    # Fall back to single polling if batch poll fails
                    use_batch_poll = False

            # Single completion polling (fallback)
            wc = self.cmid.get_send_comp()
            if wc is not None:
                if wc.status != 0:
                    raise RuntimeError(f"RDMA Write failed with status {wc.status}")
                completed += 1
                spin_count = 0  # Reset spin count on successful completion
            elif time.monotonic() - start > timeout_sec:
                if completed == 0:
                    raise TimeoutError(f"Write completion timeout after {timeout_ms}ms")
                break
            else:
                spin_count += 1
                if spin_count > SPIN_ITERATIONS:
                    time.sleep(0.00001)  # 10us sleep (reduced from 100us)
                    spin_count = 0

        # NOTE: GPU MR cleanup is now handled by _wait_and_cleanup_gpu_mrs()
        # which is called at the end of post_rdma_write_gpu_direct().
        # This ensures all chunks complete before any MR is released,
        # preventing out-of-order completion race conditions.

        return completed

    def _wait_and_cleanup_gpu_mrs(self, count: int, timeout_ms: int = 30000) -> None:
        """Wait for GPU Direct write completions and release MRs in FIFO order.

        RC QP guarantees completions arrive in the same order as work requests
        were posted, so FIFO cleanup (pop from front of list) is safe.

        Args:
            count: Number of completions to wait for
            timeout_ms: Timeout in milliseconds (default 30s for large transfers)

        Raises:
            TimeoutError: If timeout expires before all completions received
            RuntimeError: If any completion has error status
        """
        import time
        start = time.monotonic()
        timeout_sec = timeout_ms / 1000.0
        completed = 0

        send_cq = getattr(self.cmid, 'send_cq', None)
        use_batch_poll = send_cq is not None and hasattr(send_cq, 'poll')

        while completed < count:
            if use_batch_poll:
                try:
                    remaining = count - completed
                    npolled, wc_list = send_cq.poll(remaining)
                    if npolled > 0:
                        for wc in wc_list[:npolled]:
                            if wc.status != 0:
                                # Cleanup all pending MRs on error
                                self._pending_gpu_mrs.clear()
                                raise RuntimeError(f"RDMA Write failed with status {wc.status}")
                            # FIFO cleanup - remove oldest MR
                            if self._pending_gpu_mrs:
                                self._pending_gpu_mrs.pop(0)
                        completed += npolled
                        continue
                except RuntimeError:
                    raise
                except Exception:
                    use_batch_poll = False

            # Single completion polling (fallback)
            wc = self.cmid.get_send_comp()
            if wc is not None:
                if wc.status != 0:
                    # Cleanup all pending MRs on error
                    self._pending_gpu_mrs.clear()
                    raise RuntimeError(f"RDMA Write failed with status {wc.status}")
                # FIFO cleanup - remove oldest MR
                if self._pending_gpu_mrs:
                    self._pending_gpu_mrs.pop(0)
                completed += 1
            elif time.monotonic() - start > timeout_sec:
                raise TimeoutError(
                    f"GPU Direct write completion timeout: got {completed}/{count} after {timeout_ms}ms"
                )
            else:
                time.sleep(0.00001)  # 10us spin

    def _post_send(self, data: bytes | bytearray) -> None:
        """Post a send work request (blocking)."""
        mr = self._ensure_send_mr(len(data))
        mr.write(data, len(data))
        # Use CMID's simplified post_send that takes MR directly
        self.cmid.post_send(mr, length=len(data))

    def _post_recv(self, size: int) -> MR:
        """Post a receive work request and return MR (blocking)."""
        mr = self._ensure_recv_mr(size)
        # Use CMID's simplified post_recv that takes MR directly
        self.cmid.post_recv(mr, length=size)
        return mr

    def prepost_recv(self, size: int) -> MR:
        """Pre-post a receive work request. Call BEFORE remote sends.

        This is the correct RDMA pattern: post receive WR before the sender
        transmits, so the adapter has a buffer ready when data arrives.

        Args:
            size: Maximum size of data to receive

        Returns:
            MR that will contain received data after wait_recv() completes
        """
        return self._post_recv(size)

    def wait_recv(self, mr: MR) -> bytes:
        """Wait for a pre-posted receive to complete.

        Args:
            mr: The MR returned from prepost_recv()

        Returns:
            The received data as bytes
        """
        logger.info(f"wait_recv: Called with MR length={mr.length}")
        nbytes = self._poll_recv_cq()
        logger.info(f"wait_recv: Received {nbytes} bytes")
        return mr.read(nbytes, 0)

    async def wait_recv_async(self, mr: MR) -> bytes:
        """Wait for a pre-posted receive to complete (async wrapper).

        Args:
            mr: The MR returned from prepost_recv()

        Returns:
            The received data as bytes
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.wait_recv, mr)

    def _poll_send_cq(self, timeout_ms: int = 5000) -> None:
        """Poll send CQ until completion (blocking with timeout)."""
        import time
        start = time.monotonic()
        timeout_sec = timeout_ms / 1000.0
        while True:
            wc = self.cmid.get_send_comp()
            if wc is not None:
                if wc.status != 0:
                    raise RuntimeError(f"Send failed with status {wc.status}")
                return
            if time.monotonic() - start > timeout_sec:
                raise TimeoutError(f"Send completion timeout after {timeout_ms}ms")
            time.sleep(0.0001)

    def _poll_recv_cq(self, timeout_ms: int = 5000) -> int:
        """Poll recv CQ until completion (blocking with timeout). Returns bytes received."""
        import time
        logger.info(f"_poll_recv_cq: Starting poll (timeout={timeout_ms}ms)")
        start = time.monotonic()
        timeout_sec = timeout_ms / 1000.0
        poll_count = 0
        while True:
            wc = self.cmid.get_recv_comp()
            poll_count += 1
            if wc is not None:
                logger.info(f"_poll_recv_cq: Got completion after {poll_count} polls, status={wc.status}, bytes={wc.byte_len}")
                if wc.status != 0:
                    raise RuntimeError(f"Recv failed with status {wc.status}")
                return wc.byte_len
            if time.monotonic() - start > timeout_sec:
                logger.info(f"_poll_recv_cq: Timeout after {poll_count} polls")
                raise TimeoutError(f"Recv completion timeout after {timeout_ms}ms")
            time.sleep(0.0001)

    async def send(self, data: bytes | bytearray) -> None:
        """
        Send data over RDMA (async wrapper).

        Args:
            data: Data to send
        """
        if self._closed:
            raise RuntimeError("Connection is closed")

        # Run blocking operations in thread pool
        loop = asyncio.get_event_loop()

        def _do_send():
            self._post_send(data)
            self._poll_send_cq()

        await loop.run_in_executor(None, _do_send)

    async def recv(self, buffer: bytearray) -> int:
        """
        Receive data into buffer over RDMA (async wrapper).

        Args:
            buffer: Buffer to receive into (will be filled with received data)

        Returns:
            Number of bytes received
        """
        if self._closed:
            raise RuntimeError("Connection is closed")

        loop = asyncio.get_event_loop()

        def _do_recv():
            # Post receive for expected size
            mr = self._post_recv(len(buffer))
            # Wait for completion
            nbytes = self._poll_recv_cq()
            # Copy received data from MR buffer to caller's buffer
            data = mr.read(nbytes, 0)
            buffer[:nbytes] = data
            return nbytes

        return await loop.run_in_executor(None, _do_recv)

    async def close(self) -> None:
        """Close the connection."""
        if self._closed:
            return

        self._closed = True

        # Close TCP socket
        if self._tcp_socket:
            try:
                self._tcp_socket.close()
            except Exception:
                pass
            self._tcp_socket = None

        # Clean up MRs
        self._send_mr = None
        self._recv_mr = None
        self._write_mr = None
        self._remote_mr_info = None
        self._staging_mr = None
        self._staging_addr = 0
        self._staging_size = 0

        # Clean up any pending GPU MRs
        self._pending_gpu_mrs.clear()

        # Close CMID (handles QP cleanup)
        # Note: pyverbs handles cleanup when CMID goes out of scope


class PyverbsServer:
    """
    RDMA server that listens for connections using pyverbs CMID.

    Uses RDMA CM for connection management with RC (Reliable Connection) QPs.
    Uses TCP side channel for control messages to avoid thread pool exhaustion.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 13337,
        tcp_port: int | None = None,
        config: TransportConfig | None = None,
    ):
        self.host = host
        self.port = port
        self.tcp_port = tcp_port or (port + 1)  # TCP on adjacent port by default
        self.config = config or TransportConfig()

        self._server_cmid: CMID | None = None
        self._tcp_server: socket.socket | None = None
        self._running = False

    def _create_listener(self) -> CMID:
        """Create passive CMID for listening."""
        # Resolve source address from device_name if specified
        src_addr = None
        if self.config.device_name:
            from .utils import get_device_ip_address
            src_addr = get_device_ip_address(self.config.device_name)
            if src_addr:
                logger.info(f"Binding to device {self.config.device_name} via {src_addr}")

        # Fall back to self.host if no device-specific IP
        if src_addr is None and self.host != "0.0.0.0":
            src_addr = self.host

        # Create address info for passive (server) side
        ai = AddrInfo(
            src=src_addr,
            src_service=str(self.port),
            port_space=ce.RDMA_PS_TCP,
            flags=ce.RAI_PASSIVE,
        )

        # Create QP init attributes
        qia = create_qp_init_attr(self.config)

        # Create CMID with QP attributes
        cmid = CMID(creator=ai, qp_init_attr=qia)
        return cmid

    def start_listening(self) -> None:
        """Start listening for connections (call before accept loop).

        Starts both RDMA CM listener and TCP control channel listener.
        """
        # Start RDMA CM listener
        self._server_cmid = self._create_listener()
        self._server_cmid.listen(backlog=10)

        # Start TCP control channel listener
        self._tcp_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tcp_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._tcp_server.setblocking(False)
        self._tcp_server.bind((self.host, self.tcp_port))
        self._tcp_server.listen(10)

        self._running = True
        logger.info(f"RDMA server listening on {self.host}:{self.port}")
        logger.info(f"TCP control server listening on {self.host}:{self.tcp_port}")

    def accept(self, prepost_recv_size: int | None = None) -> PyverbsConnection:
        """
        Accept a new connection (blocking).

        NOTE: This method does NOT accept TCP connections. Use accept_async()
        for the full TCP + RDMA accept flow.

        Args:
            prepost_recv_size: If provided, pre-post a recv WR of this size
                              before returning. This ensures the connection is
                              ready to receive before the client can send.

        Returns:
            PyverbsConnection for the accepted client (without TCP socket)
        """
        if not self._running or self._server_cmid is None:
            raise RuntimeError("Server not listening")

        # Get incoming connection request (blocking)
        logger.info("Waiting for connection request...")
        conn_cmid = self._server_cmid.get_request()
        logger.info("Got connection request, calling accept()...")

        # Accept the connection
        conn_cmid.accept()
        logger.info("Connection accepted successfully")

        conn = PyverbsConnection(conn_cmid, is_server=True)

        # Pre-post recv before returning - ensures Recv WR is ready
        # before client can send anything
        if prepost_recv_size is not None:
            conn.prepost_recv(prepost_recv_size)
            logger.info(f"Pre-posted initial recv ({prepost_recv_size} bytes)")

        return conn

    async def accept_async(self, prepost_recv_size: int | None = None) -> PyverbsConnection:
        """Accept a new connection (async).

        Accepts both TCP (control channel) and RDMA connections.
        Client connects TCP first, then RDMA - this order ensures
        the TCP socket is ready before we accept RDMA.

        Args:
            prepost_recv_size: If provided, pre-post a recv WR of this size
                              before returning. This ensures the connection is
                              ready to receive before the client can send.

        Returns:
            PyverbsConnection with both TCP and RDMA channels
        """
        if not self._running or self._server_cmid is None or self._tcp_server is None:
            raise RuntimeError("Server not listening")

        loop = asyncio.get_event_loop()

        # Accept TCP connection first (client connects TCP before RDMA)
        # This is truly async - uses epoll/select, not thread pool
        logger.info("Waiting for TCP connection...")
        tcp_sock, tcp_addr = await loop.sock_accept(self._tcp_server)
        tcp_sock.setblocking(False)
        logger.info(f"TCP connection accepted from {tcp_addr}")

        # Accept RDMA connection (blocking call, run in executor)
        logger.info("Waiting for RDMA connection...")
        conn_cmid = await loop.run_in_executor(None, self._server_cmid.get_request)
        await loop.run_in_executor(None, conn_cmid.accept)
        logger.info("RDMA connection accepted")

        # Create connection with both TCP and RDMA
        conn = PyverbsConnection(conn_cmid, is_server=True, tcp_socket=tcp_sock)

        # Pre-post recv before returning (for RDMA bulk data path)
        if prepost_recv_size is not None:
            conn.prepost_recv(prepost_recv_size)
            logger.info(f"Pre-posted initial recv ({prepost_recv_size} bytes)")

        return conn

    def stop(self) -> None:
        """Stop the server."""
        self._running = False
        self._server_cmid = None

        # Close TCP server socket
        if self._tcp_server:
            try:
                self._tcp_server.close()
            except Exception:
                pass
            self._tcp_server = None

        logger.info("RDMA server stopped")


class PyverbsClient:
    """
    RDMA client that connects to a server using pyverbs CMID.

    Connects both TCP (control channel) and RDMA (data channel).
    """

    def __init__(
        self,
        host: str,
        port: int = 13337,
        tcp_port: int | None = None,
        config: TransportConfig | None = None,
    ):
        self.host = host
        self.port = port
        self.tcp_port = tcp_port or (port + 1)  # TCP on adjacent port by default
        self.config = config or TransportConfig()

        self._cmid: CMID | None = None
        self._tcp_socket: socket.socket | None = None
        self._connection: PyverbsConnection | None = None

    def connect(self) -> PyverbsConnection:
        """
        Connect to server (blocking).

        Connects TCP first (control channel), then RDMA (data channel).
        This order matches the server's accept order.

        Returns:
            PyverbsConnection for communicating with server
        """
        # Connect TCP first (control channel)
        logger.info(f"Connecting TCP to {self.host}:{self.tcp_port}...")
        self._tcp_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tcp_socket.connect((self.host, self.tcp_port))
        self._tcp_socket.setblocking(False)
        logger.info("TCP connected")

        # Resolve source address from device_name if specified
        src_addr = None
        if self.config.device_name:
            from .utils import get_device_ip_address
            src_addr = get_device_ip_address(self.config.device_name)
            if src_addr:
                logger.info(f"Using device {self.config.device_name} via {src_addr}")

        # Create address info for active (client) side
        ai = AddrInfo(
            src=src_addr,  # Bind to specific device if specified
            dst=self.host,
            dst_service=str(self.port),
            port_space=ce.RDMA_PS_TCP,
        )

        # Create QP init attributes
        qia = create_qp_init_attr(self.config)

        # Create CMID and connect RDMA
        logger.info(f"Connecting RDMA to {self.host}:{self.port}...")
        self._cmid = CMID(creator=ai, qp_init_attr=qia)
        self._cmid.connect()
        logger.info("RDMA connected")

        self._connection = PyverbsConnection(self._cmid, is_server=False, tcp_socket=self._tcp_socket)
        logger.info(f"Connected to {self.host}:{self.port} (RDMA) and {self.tcp_port} (TCP)")
        return self._connection

    async def connect_async(self) -> PyverbsConnection:
        """Connect to server (async wrapper)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.connect)

    def close(self) -> None:
        """Close the client connection."""
        if self._connection:
            # Connection cleanup
            self._connection = None
        self._cmid = None

        # Close TCP socket
        if self._tcp_socket:
            try:
                self._tcp_socket.close()
            except Exception:
                pass
            self._tcp_socket = None
