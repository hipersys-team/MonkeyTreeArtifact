"""Checkpoint server that receives and stores checkpoints in memory over RDMA."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import io
import logging
import signal
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import os

from rdma_checkpoint.protocol import (
    MessageType,
    TensorHeader,
    BytesHeader,
    CheckpointMetadata,
    CheckpointGroupMetadata,
    ShardInfo,
    MRInfo,
    ManifestEntry,
    TransferManifest,
    TransferComplete,
    BatchManifest,
)
from rdma_checkpoint.pyverbs_transport import (
    PyverbsServer,
    PyverbsConnection,
    TransportConfig,
)
from pyverbs.mr import MR
from pyverbs.enums import IBV_ACCESS_LOCAL_WRITE, IBV_ACCESS_REMOTE_WRITE

# Default write buffer size: 40GB for large model checkpoints (8B+ with optimizer state)
DEFAULT_WRITE_BUFFER_SIZE = 40 * 1024 * 1024 * 1024

# Enable full tensor verification (checksums entire tensor, not just first 1KB)
VERIFY_RECEIVED_DATA = os.environ.get("RDMA_VERIFY_RECEIVED", "").lower() in ("1", "true", "yes")


def _allocate_buffer_fast(size: int) -> int:
    """Allocate large buffer using mmap with pre-faulting and CUDA pinning.

    MAP_POPULATE pre-faults pages during mmap() call, avoiding
    lazy page faults later. cudaHostRegister() pins the memory with CUDA
    for DMA transfers (like PyTorch's pin_memory=True).
    """
    import os

    libc = ctypes.CDLL("libc.so.6", use_errno=True)

    # mmap flags
    PROT_READ = 0x1
    PROT_WRITE = 0x2
    MAP_PRIVATE = 0x02
    MAP_ANONYMOUS = 0x20
    MAP_POPULATE = 0x08000  # Pre-fault pages

    mmap_func = libc.mmap
    mmap_func.restype = ctypes.c_void_p
    mmap_func.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                          ctypes.c_int, ctypes.c_int, ctypes.c_long]

    addr = mmap_func(
        None,  # Let kernel choose address
        size,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE,
        -1,  # No file descriptor
        0    # Offset
    )

    if addr == ctypes.c_void_p(-1).value:
        errno = ctypes.get_errno()
        raise OSError(errno, f"mmap failed: {os.strerror(errno)}")

    # Register with CUDA for DMA transfers (like pin_memory=True)
    try:
        import torch
        # cudaHostRegisterDefault = 0 (basic registration)
        # cudaHostRegisterPortable = 1 (portable across CUDA contexts)
        cudart = torch.cuda.cudart()
        result = cudart.cudaHostRegister(addr, size, 0)  # 0 = cudaHostRegisterDefault
        if result != 0:
            logging.getLogger(__name__).warning(
                f"cudaHostRegister failed for {size / (1024**3):.1f} GB buffer (error {result}). "
                "CPU-GPU copies will be slower."
            )
    except Exception as e:
        logging.getLogger(__name__).warning(
            f"Could not register buffer with CUDA: {e}. CPU-GPU copies will be slower."
        )

    return addr


def _free_buffer(addr: int, size: int) -> None:
    """Free mmap'd buffer and unregister from CUDA."""
    # Unregister from CUDA first (ignore errors)
    try:
        import torch
        cudart = torch.cuda.cudart()
        cudart.cudaHostUnregister(addr)
    except Exception:
        pass

    libc = ctypes.CDLL("libc.so.6")
    libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class TransferTimingStats:
    """Accumulated timing stats for a single transfer.

    Tracks time spent in different phases to identify bottlenecks.
    """
    start_time: float = 0.0
    total_bytes: int = 0
    total_batches: int = 0
    time_mr_registration: float = 0.0    # MR registration for write buffer
    time_begin_checkpoint: float = 0.0   # BEGIN_CHECKPOINT handler (incl MR_INFO send)
    time_recv_messages: float = 0.0      # TCP recv blocking
    time_deserialize: float = 0.0        # Parsing batch manifests
    time_mr_reads: float = 0.0           # Reading from MR buffer
    time_data_copy: float = 0.0          # Actual memcpy for multi-chunk
    time_store_refs: float = 0.0         # Creating tensor references
    time_send_ack: float = 0.0           # Sending BATCH_ACK
    time_finalize: float = 0.0           # END_CHECKPOINT processing


def get_mr_numpy_view(mr, size: int, offset: int = 0) -> np.ndarray:
    """Get zero-copy numpy view into MR buffer.

    Creates a numpy array that directly references the MR's memory.
    No data is copied - the array views the same memory.

    WARNING: The returned array is only valid while the MR exists
    and the buffer region hasn't been overwritten.

    Args:
        mr: The pyverbs MR object
        size: Number of bytes to view
        offset: Byte offset into the buffer

    Returns:
        numpy.ndarray of uint8 viewing the buffer memory
    """
    buf_ptr = mr.buf + offset
    array_type = ctypes.c_uint8 * size
    c_array = array_type.from_address(buf_ptr)
    return np.frombuffer(c_array, dtype=np.uint8)


@dataclass
class StoredTensor:
    """A tensor stored in memory (zero-copy from MR buffer)."""

    header: TensorHeader
    # Zero-copy: store MR reference + location instead of copying data
    _mr: Any = None  # MR object (keeps buffer alive)
    _offset: int = 0
    _size: int = 0
    _data: np.ndarray | None = None  # Legacy: direct data storage (for multi-chunk reassembly)

    @property
    def data(self) -> np.ndarray:
        """Get numpy view of tensor data (zero-copy if using MR reference)."""
        if self._data is not None:
            return self._data
        if self._mr is not None:
            return get_mr_numpy_view(self._mr, self._size, self._offset)
        raise ValueError("No MR reference or data set")


@dataclass
class StoredBytes:
    """Non-tensor bytes data stored in memory."""

    header: BytesHeader
    data: bytes


@dataclass
class StoredCheckpoint:
    """A complete checkpoint stored in memory."""

    metadata: CheckpointMetadata
    tensors: dict[str, StoredTensor] = field(default_factory=dict)  # fqn -> tensor
    bytes_data: dict[str, StoredBytes] = field(default_factory=dict)  # fqn -> bytes
    dcp_metadata_bytes: bytes = b""  # Serialized DCP metadata
    complete: bool = False
    created_at: float = field(default_factory=time.time)
    transfer_start_time: float = 0.0  # perf_counter when transfer began

    @property
    def size_bytes(self) -> int:
        tensor_size = sum(t.data.nbytes for t in self.tensors.values())
        bytes_size = sum(len(b.data) for b in self.bytes_data.values())
        return tensor_size + bytes_size


@dataclass
class StoredCheckpointGroup:
    """
    A group of checkpoints from multiple ranks.

    Phase 2: Used for multi-worker/FSDP scenarios where each rank sends its shard.
    """

    metadata: CheckpointGroupMetadata
    shards: dict[int, StoredCheckpoint] = field(default_factory=dict)  # rank -> checkpoint
    complete: bool = False
    created_at: float = field(default_factory=time.time)

    @property
    def size_bytes(self) -> int:
        return sum(s.size_bytes for s in self.shards.values())


class CheckpointServer:
    """
    Server that receives checkpoints over RDMA and stores them in memory.

    Uses pyverbs for RDMA transport via RDMA CM connections.

    Maintains a configurable number of recent checkpoints in memory for fast
    recovery. Older checkpoints are evicted when the limit is reached.

    Example:
        server = CheckpointServer(host="0.0.0.0", port=13337, max_checkpoints=2)
        await server.start()
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 13337,
        max_checkpoints: int = 2,
        device_name: str | None = None,
        gid_index: int = 0,
        write_buffer_size: int = DEFAULT_WRITE_BUFFER_SIZE,
    ):
        self.host = host
        self.port = port
        self.max_checkpoints = max_checkpoints
        self.device_name = device_name
        self.gid_index = gid_index
        self.write_buffer_size = write_buffer_size

        # Checkpoint storage: OrderedDict for LRU eviction
        self._checkpoints: OrderedDict[str, StoredCheckpoint] = OrderedDict()
        self._current_writes: dict[int, StoredCheckpoint] = {}  # conn_id -> in-progress checkpoint

        # Checkpoint group storage (Phase 2: multi-rank/FSDP)
        self._checkpoint_groups: OrderedDict[str, StoredCheckpointGroup] = OrderedDict()
        self._pending_groups: dict[str, StoredCheckpointGroup] = {}  # group_id -> in-progress group
        self._group_completion_events: dict[str, asyncio.Event] = {}
        self._connection_groups: dict[int, tuple[str, int]] = {}  # conn_id -> (group_id, rank)

        # Write buffer MRs for one-sided RDMA Write (per-connection)
        self._connection_write_mrs: dict[int, MR] = {}

        # Pre-allocated write buffer (allocated at start, registered per-connection)
        self._preallocated_buffer: int = 0  # Memory address (0 = not allocated)
        self._preallocated_buffer_size: int = 0

        # Pending chunks for multi-chunk items (for items larger than buffer)
        # Key: (conn_id, fqn), Value: {'chunks': [data, ...], 'metadata': ManifestEntry}
        self._pending_chunks: dict[tuple[int, str], dict] = {}

        self._server: PyverbsServer | None = None
        self._shutdown_event = asyncio.Event()

    @property
    def checkpoint_ids(self) -> list[str]:
        """List of stored checkpoint IDs, newest first."""
        return list(reversed(self._checkpoints.keys()))

    @property
    def latest_checkpoint_id(self) -> str | None:
        """ID of the most recent checkpoint."""
        if self._checkpoints:
            return next(reversed(self._checkpoints.keys()))
        return None

    def get_checkpoint(self, checkpoint_id: str) -> StoredCheckpoint | None:
        """Get a stored checkpoint by ID."""
        return self._checkpoints.get(checkpoint_id)

    def get_checkpoint_group(self, group_id: str) -> StoredCheckpointGroup | None:
        """Get a stored checkpoint group by ID."""
        return self._checkpoint_groups.get(group_id)

    @property
    def checkpoint_group_ids(self) -> list[str]:
        """List of stored checkpoint group IDs, newest first."""
        return list(reversed(self._checkpoint_groups.keys()))

    @property
    def latest_checkpoint_group_id(self) -> str | None:
        """ID of the most recent checkpoint group."""
        if self._checkpoint_groups:
            return next(reversed(self._checkpoint_groups.keys()))
        return None

    async def wait_for_group_completion(
        self,
        group_id: str,
        timeout: float = 60.0
    ) -> bool:
        """
        Wait for a checkpoint group to complete.

        Args:
            group_id: Group ID to wait for
            timeout: Max wait time in seconds

        Returns:
            True if group completed, False on timeout
        """
        if group_id in self._checkpoint_groups:
            # Already complete
            return True

        if group_id not in self._group_completion_events:
            # Unknown group
            return False

        event = self._group_completion_events[group_id]
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
            return True
        except asyncio.TimeoutError:
            return False

    async def start(self) -> None:
        """Start the checkpoint server."""
        # Create pyverbs server
        config = TransportConfig(
            device_name=self.device_name,
            gid_index=self.gid_index,
        )
        self._server = PyverbsServer(
            host=self.host,
            port=self.port,
            config=config,
        )

        # Start listening
        self._server.start_listening()

        # Pre-allocate write buffer memory (allocation is slow, registration is fast)
        if self.write_buffer_size > 0:
            logger.info(f"Pre-allocating {self.write_buffer_size / (1024**3):.1f} GB write buffer...")
            self._preallocated_buffer = _allocate_buffer_fast(self.write_buffer_size)
            self._preallocated_buffer_size = self.write_buffer_size
            logger.info(f"Write buffer pre-allocated at address 0x{self._preallocated_buffer:x}")

        logger.info(f"Checkpoint server listening on {self.host}:{self.port}")
        logger.info(f"Max checkpoints in memory: {self.max_checkpoints}")

        # Accept connections in a loop
        while not self._shutdown_event.is_set():
            try:
                # Accept both TCP (control) and RDMA (data) connections
                # TCP accept is truly async (epoll), RDMA accept uses executor
                # No pre-posted recv needed - control messages go over TCP
                conn = await self._server.accept_async()
                # Handle connection in background
                asyncio.create_task(self._handle_connection(conn))
            except Exception as e:
                if not self._shutdown_event.is_set():
                    logger.error(f"Error accepting connection: {e}")
                continue

    async def stop(self) -> None:
        """Stop the server."""
        self._shutdown_event.set()
        if self._server:
            self._server.stop()
            self._server = None

        # Free pre-allocated buffer
        if self._preallocated_buffer:
            _free_buffer(self._preallocated_buffer, self._preallocated_buffer_size)
            self._preallocated_buffer = 0

    async def _register_mr_async(self, conn: PyverbsConnection, conn_id: int) -> MR:
        """Register MR in executor to not block event loop.

        This allows MR registration to overlap with client setup time
        (e.g., while client allocates its staging MR).
        """
        loop = asyncio.get_event_loop()

        def register():
            return MR(
                conn.cmid.pd,
                length=self._preallocated_buffer_size,
                access=IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE,
                address=self._preallocated_buffer,
            )

        return await loop.run_in_executor(None, register)

    async def _handle_connection(self, conn: PyverbsConnection) -> None:
        """Handle a new client connection.

        Note: Readers close without sending END_CHECKPOINT because they only
        request data. Writers always send END_CHECKPOINT before closing.

        Uses TCP side channel for control messages to avoid thread pool exhaustion.
        TCP recv is truly async (uses epoll/select), unlike RDMA CQ polling which
        uses run_in_executor and can starve the thread pool.
        """
        conn_id = id(conn)
        logger.info(f"New connection: {conn_id}")

        # Initialize timing stats for this connection
        timing = TransferTimingStats(start_time=time.perf_counter())

        # Start async MR registration (overlaps with client setup time)
        mr_registration_task: asyncio.Task | None = None
        t_mr_reg_start: float = 0.0

        try:
            # Start MR registration asynchronously instead of blocking
            # This overlaps with client's staging MR allocation time
            if conn_id not in self._connection_write_mrs:
                logger.debug(f"Starting async MR registration for {self._preallocated_buffer_size} byte write buffer...")
                t_mr_reg_start = time.perf_counter()
                mr_registration_task = asyncio.create_task(
                    self._register_mr_async(conn, conn_id)
                )

            while True:
                try:
                    # Receive control message over TCP (truly non-blocking!)
                    # This uses asyncio sock_recv which integrates with epoll/select,
                    # not the thread pool - solving the scheduling starvation issue
                    logger.debug(f"[{conn_id}] Waiting for TCP control message...")
                    t_recv_start = time.perf_counter()
                    msg_type, payload = await conn.recv_control_message()
                    timing.time_recv_messages += time.perf_counter() - t_recv_start
                    logger.debug(f"[{conn_id}] Received {msg_type} ({len(payload)} bytes payload)")

                except ConnectionError as e:
                    logger.debug(f"Connection closed by peer: {conn_id} ({e})")
                    break
                except Exception as e:
                    # Connection closed or error
                    exc_name = type(e).__name__
                    if 'closed' in str(e).lower() or exc_name in ('ConnectionError', 'RuntimeError'):
                        logger.debug(f"Connection closed by peer: {conn_id}")
                        break
                    else:
                        raise  # Re-raise for outer handler

                # Dispatch based on message type
                if msg_type == MessageType.BEGIN_CHECKPOINT:
                    await self._handle_begin_checkpoint(
                        conn, conn_id, payload, timing, mr_registration_task
                    )
                elif msg_type == MessageType.TENSOR_HEADER:
                    await self._handle_tensor_header(conn, conn_id, payload)
                elif msg_type == MessageType.BYTES_HEADER:
                    await self._handle_bytes_header(conn, conn_id, payload)
                elif msg_type == MessageType.METADATA:
                    await self._handle_metadata(conn, conn_id, payload)
                elif msg_type == MessageType.END_CHECKPOINT:
                    await self._handle_end_checkpoint(conn, conn_id, payload, timing)
                    break  # Writer closes after END_CHECKPOINT
                elif msg_type == MessageType.REQUEST_CHECKPOINT:
                    await self._handle_request_checkpoint(conn, payload)
                elif msg_type == MessageType.REQUEST_TENSOR:
                    await self._handle_request_tensor(conn, payload)
                elif msg_type == MessageType.REQUEST_METADATA:
                    await self._handle_request_metadata(conn, payload)
                elif msg_type == MessageType.BEGIN_CHECKPOINT_GROUP:
                    await self._handle_begin_checkpoint_group(conn, conn_id, payload)
                elif msg_type == MessageType.CHECKPOINT_SHARD:
                    await self._handle_checkpoint_shard(conn, conn_id, payload)
                elif msg_type == MessageType.END_CHECKPOINT_GROUP:
                    await self._handle_end_checkpoint_group(conn, conn_id, payload)
                    break  # Writer closes after END_CHECKPOINT_GROUP
                elif msg_type == MessageType.GROUP_STATUS:
                    await self._handle_group_status(conn, payload)
                elif msg_type == MessageType.TRANSFER_COMPLETE:
                    await self._handle_transfer_complete(conn, conn_id, payload)
                elif msg_type == MessageType.BATCH_COMPLETE:
                    await self._handle_batch_complete(conn, conn_id, payload, timing)
                else:
                    logger.warning(f"Unknown message type: {msg_type}")
                    await self._send_error(conn, f"Unknown message type: {msg_type}")
                    break

        except Exception as e:
            logger.error(f"Error handling connection {conn_id}: {e}")
        finally:
            # Cleanup incomplete checkpoint if any
            if conn_id in self._current_writes:
                ckpt = self._current_writes.pop(conn_id)
                if not ckpt.complete:
                    logger.warning(f"Discarding incomplete checkpoint {ckpt.metadata.checkpoint_id}")

            # Keep MRs alive - checkpoint's StoredTensor objects hold references to them
            # MR cleanup happens via Python GC when checkpoint is evicted
            # Just remove from connection tracking dict (MRs stay alive via StoredTensor._mr refs)
            if conn_id in self._connection_write_mrs:
                # Don't delete the MRs themselves - just remove from tracking dict
                self._connection_write_mrs.pop(conn_id)

            # Cleanup pending chunks for this connection
            pending_keys = [k for k in self._pending_chunks.keys() if k[0] == conn_id]
            for key in pending_keys:
                logger.warning(f"Discarding incomplete chunked item: {key[1]}")
                del self._pending_chunks[key]

            await conn.close()
            logger.info(f"Connection closed: {conn_id}")

    async def _handle_begin_checkpoint(
        self,
        conn: PyverbsConnection,
        conn_id: int,
        payload: bytes,
        timing: TransferTimingStats,
        mr_task: asyncio.Task | None = None,
    ) -> None:
        """Handle BEGIN_CHECKPOINT message.

        If MR registration was started asynchronously, awaits completion here.
        This allows MR registration to overlap with client setup time.
        """
        t_begin = time.perf_counter()

        meta = CheckpointMetadata.deserialize(payload)
        logger.info(f"Beginning checkpoint: {meta.checkpoint_id}")

        # Create new checkpoint entry
        # Store transfer_start_time from connection establishment for accurate total_load_time
        self._current_writes[conn_id] = StoredCheckpoint(
            metadata=meta,
            transfer_start_time=timing.start_time,
        )

        # Await async MR registration if not complete
        if mr_task is not None and conn_id not in self._connection_write_mrs:
            write_mr = await mr_task
            self._connection_write_mrs[conn_id] = write_mr
            timing.time_mr_registration = time.perf_counter() - t_begin
            logger.debug(
                f"MR registration completed (async): "
                f"addr=0x{write_mr.buf:x}, rkey={write_mr.rkey} "
                f"({timing.time_mr_registration:.3f}s)"
            )

        # Use registered MR
        write_mr = self._connection_write_mrs[conn_id]
        mr_info = MRInfo(
            addr=write_mr.buf,
            rkey=write_mr.rkey,
            size=self.write_buffer_size,
        )
        await self._send_message(conn, MessageType.MR_INFO, mr_info.serialize())

        timing.time_begin_checkpoint += time.perf_counter() - t_begin
        logger.debug(
            f"Sent MR info: addr=0x{mr_info.addr:x}, rkey={mr_info.rkey}, size={mr_info.size}"
        )

    async def _handle_tensor_header(self, conn: PyverbsConnection, conn_id: int, payload: bytes) -> None:
        """Handle TENSOR_HEADER + tensor data."""
        header = TensorHeader.deserialize(payload)

        ckpt = self._current_writes.get(conn_id)
        if not ckpt:
            await self._send_error(conn, "No active checkpoint")
            return

        # Pre-post receive for tensor data before client sends it
        data_mr = conn.prepost_recv(header.byte_size)
        data = await conn.wait_recv_async(data_mr)

        # Store tensor
        stored = StoredTensor(
            header=header,
            _data=np.frombuffer(data, dtype=np.uint8).copy(),
        )
        ckpt.tensors[header.fqn] = stored

        logger.debug(f"Received tensor {header.fqn}: {header.shape}, {header.byte_size} bytes")
        await self._send_ack(conn)

    async def _handle_bytes_header(self, conn: PyverbsConnection, conn_id: int, payload: bytes) -> None:
        """Handle BYTES_HEADER + bytes data."""
        header = BytesHeader.deserialize(payload)

        ckpt = self._current_writes.get(conn_id)
        if not ckpt:
            await self._send_error(conn, "No active checkpoint")
            return

        # Pre-post receive for bytes data before client sends it
        data_mr = conn.prepost_recv(header.byte_size)
        data = await conn.wait_recv_async(data_mr)

        # Store bytes
        stored = StoredBytes(
            header=header,
            data=bytes(data),
        )
        ckpt.bytes_data[header.fqn] = stored

        logger.debug(f"Received bytes {header.fqn}: {header.byte_size} bytes")
        await self._send_ack(conn)

    async def _handle_metadata(self, conn: PyverbsConnection, conn_id: int, payload: bytes) -> None:
        """Handle DCP METADATA message."""
        ckpt = self._current_writes.get(conn_id)
        if not ckpt:
            await self._send_error(conn, "No active checkpoint")
            return

        ckpt.dcp_metadata_bytes = payload
        logger.debug(f"Received DCP metadata: {len(payload)} bytes")
        await self._send_ack(conn)

    async def _handle_end_checkpoint(
        self,
        conn: PyverbsConnection,
        conn_id: int,
        payload: bytes,
        timing: TransferTimingStats,
    ) -> None:
        """Handle END_CHECKPOINT message."""
        t_finalize_start = time.perf_counter()

        final_meta = CheckpointMetadata.deserialize(payload)

        ckpt = self._current_writes.get(conn_id)
        if not ckpt:
            await self._send_error(conn, "No active checkpoint")
            return

        # Update metadata
        ckpt.metadata = final_meta
        ckpt.complete = True

        # Check if this checkpoint is part of a group
        group_info = self._connection_groups.get(conn_id)
        if group_info:
            group_id, rank = group_info
            group = self._pending_groups.get(group_id)
            if group:
                # Add checkpoint to group's shards
                group.shards[rank] = ckpt
                group.metadata.received_shards.add(rank)
                group.metadata.shard_metadata[rank] = final_meta

                logger.info(
                    f"Checkpoint shard complete: rank {rank} for group {group_id} - "
                    f"{final_meta.tensor_count} tensors, {final_meta.total_bytes / 1e9:.2f} GB"
                )

                # Check if group is complete
                if group.metadata.is_complete:
                    group.complete = True
                    # Move to stored groups
                    self._checkpoint_groups[group_id] = group
                    del self._pending_groups[group_id]

                    # Signal completion
                    if group_id in self._group_completion_events:
                        self._group_completion_events[group_id].set()

                    # Evict old groups if needed
                    while len(self._checkpoint_groups) > self.max_checkpoints:
                        oldest_id, oldest = self._checkpoint_groups.popitem(last=False)
                        logger.info(
                            f"Evicted old checkpoint group: {oldest_id} ({oldest.size_bytes / 1e9:.2f} GB)"
                        )

                    logger.info(
                        f"Checkpoint group complete: {group_id} - "
                        f"{len(group.shards)} shards, {group.size_bytes / 1e9:.2f} GB"
                    )

            # Clean up connection tracking
            del self._connection_groups[conn_id]
        else:
            # Standalone checkpoint (not part of a group)
            self._checkpoints[final_meta.checkpoint_id] = ckpt

            # Evict old checkpoints if needed
            while len(self._checkpoints) > self.max_checkpoints:
                oldest_id, oldest = self._checkpoints.popitem(last=False)
                logger.info(f"Evicted old checkpoint: {oldest_id} ({oldest.size_bytes / 1e9:.2f} GB)")

            logger.info(
                f"Checkpoint complete: {final_meta.checkpoint_id} - "
                f"{final_meta.tensor_count} tensors, {final_meta.total_bytes / 1e9:.2f} GB"
            )

        # Remove from current writes
        del self._current_writes[conn_id]

        timing.time_finalize += time.perf_counter() - t_finalize_start

        await self._send_ack(conn)

        # Print detailed timing summary
        total_time = time.perf_counter() - timing.start_time
        if total_time > 0 and timing.total_bytes > 0:
            bandwidth_gbps = (timing.total_bytes * 8) / (total_time * 1e9)

            # Sanity check: bandwidth can't exceed network line rate
            if bandwidth_gbps > 100:
                logger.warning(
                    f"SUSPICIOUS: Reported bandwidth ({bandwidth_gbps:.1f} Gbps) exceeds 100G line rate. "
                    f"This may indicate data was not actually transferred via RDMA - "
                    f"timing is based on manifest-reported sizes, not actual data verification."
                )

            # Calculate accounted time
            accounted_time = (
                timing.time_mr_registration +
                timing.time_begin_checkpoint +
                timing.time_recv_messages +
                timing.time_deserialize +
                timing.time_mr_reads +
                timing.time_data_copy +
                timing.time_store_refs +
                timing.time_send_ack +
                timing.time_finalize
            )
            unaccounted_time = total_time - accounted_time

            logger.info(
                f"=== Transfer Complete: {timing.total_bytes / 1e9:.2f} GB in "
                f"{total_time:.2f}s = {bandwidth_gbps:.1f} Gbps ==="
            )
            logger.info(f"  Batches: {timing.total_batches}")
            logger.info(f"  Time breakdown:")
            logger.info(
                f"    MR registration:      {timing.time_mr_registration:.3f}s "
                f"({100*timing.time_mr_registration/total_time:.1f}%)"
            )
            logger.info(
                f"    BEGIN_CHECKPOINT:     {timing.time_begin_checkpoint:.3f}s "
                f"({100*timing.time_begin_checkpoint/total_time:.1f}%)"
            )
            logger.info(
                f"    Waiting for messages: {timing.time_recv_messages:.3f}s "
                f"({100*timing.time_recv_messages/total_time:.1f}%)"
            )
            logger.info(
                f"    Deserialize manifests: {timing.time_deserialize:.3f}s "
                f"({100*timing.time_deserialize/total_time:.1f}%)"
            )
            logger.info(
                f"    MR buffer reads:      {timing.time_mr_reads:.3f}s "
                f"({100*timing.time_mr_reads/total_time:.1f}%)"
            )
            logger.info(
                f"    Data copies:          {timing.time_data_copy:.3f}s "
                f"({100*timing.time_data_copy/total_time:.1f}%)"
            )
            logger.info(
                f"    Store references:     {timing.time_store_refs:.3f}s "
                f"({100*timing.time_store_refs/total_time:.1f}%)"
            )
            logger.info(
                f"    Send ACKs:            {timing.time_send_ack:.3f}s "
                f"({100*timing.time_send_ack/total_time:.1f}%)"
            )
            logger.info(
                f"    Finalize checkpoint:  {timing.time_finalize:.3f}s "
                f"({100*timing.time_finalize/total_time:.1f}%)"
            )
            logger.info(
                f"    Unaccounted:          {unaccounted_time:.3f}s "
                f"({100*unaccounted_time/total_time:.1f}%)"
            )

    async def _handle_transfer_complete(self, conn: PyverbsConnection, conn_id: int, payload: bytes) -> None:
        """Handle TRANSFER_COMPLETE message - bulk RDMA Write transfer is done.

        Note: This is the legacy single-batch transfer path.
        """
        complete = TransferComplete.deserialize(payload)

        ckpt = self._current_writes.get(conn_id)
        if not ckpt:
            await self._send_error(conn, "No active checkpoint")
            return

        write_mr = self._connection_write_mrs[conn_id]

        # Read manifest from buffer start (offset 0)
        manifest_data = write_mr.read(complete.manifest_size, 0)
        manifest = TransferManifest.deserialize(manifest_data)

        logger.info(
            f"Transfer complete for {manifest.checkpoint_id}: "
            f"{len(manifest.entries)} entries, {complete.total_bytes} bytes"
        )

        # Parse each entry from the buffer
        for entry in manifest.entries:
            data = write_mr.read(entry.size, entry.offset)

            if entry.is_tensor:
                header = TensorHeader(
                    fqn=entry.fqn,
                    shape=entry.shape,
                    dtype=entry.dtype,
                    numel=entry.numel,
                    byte_size=entry.size,
                    index=entry.index,
                )
                stored = StoredTensor(
                    header=header,
                    _data=np.frombuffer(data, dtype=np.uint8).copy(),
                )
                ckpt.tensors[entry.fqn] = stored
                logger.debug(f"Stored tensor {entry.fqn}: {entry.shape}, {entry.size} bytes")
            else:
                header = BytesHeader(
                    fqn=entry.fqn,
                    byte_size=entry.size,
                    index=entry.index,
                )
                stored = StoredBytes(
                    header=header,
                    data=bytes(data),
                )
                ckpt.bytes_data[entry.fqn] = stored
                logger.debug(f"Stored bytes {entry.fqn}: {entry.size} bytes")

        await self._send_ack(conn)

    async def _handle_batch_complete(
        self,
        conn: PyverbsConnection,
        conn_id: int,
        payload: bytes,
        timing: TransferTimingStats,
    ) -> None:
        """Handle BATCH_COMPLETE - process batch entries.

        Only sends ACK on final batch to eliminate TCP synchronization overhead.
        Non-final batches are processed without ACK (fire-and-forget from client).

        Supports multi-chunk items that span multiple batches. Chunks are
        buffered until all parts are received, then reassembled.
        """
        t_start = time.perf_counter()
        batch = BatchManifest.deserialize(payload)
        t_deserialize = time.perf_counter()
        timing.time_deserialize += t_deserialize - t_start

        ckpt = self._current_writes.get(conn_id)
        if not ckpt:
            await self._send_error(conn, "No active checkpoint")
            return

        write_mr = self._connection_write_mrs[conn_id]

        logger.info(
            f"Processing batch {batch.batch_index}: {len(batch.entries)} entries, "
            f"{batch.batch_size} bytes (final={batch.is_final})"
        )

        # Accumulate batch bytes
        timing.total_bytes += batch.batch_size
        timing.total_batches += 1

        # Process batch entries
        await self._process_batch_entries(conn_id, ckpt, batch, write_mr, timing)

        # ACK ALL batches - client waits before reusing buffer
        # This prevents race condition where client overwrites buffer while we're still reading
        t_ack_start = time.perf_counter()
        await self._send_batch_ack(conn)
        t_ack = time.perf_counter()
        timing.time_send_ack += t_ack - t_ack_start

        if batch.is_final:
            logger.info(f"All batches received for checkpoint {batch.checkpoint_id}")

        # Timing breakdown for performance analysis
        t_end = time.perf_counter()
        logger.info(
            f"Batch {batch.batch_index} timing: "
            f"deserialize={1000*(t_deserialize-t_start):.1f}ms, "
            f"total_handler={1000*(t_end-t_start):.1f}ms"
        )

    async def _process_batch_entries(
        self,
        conn_id: int,
        ckpt: StoredCheckpoint,
        batch: BatchManifest,
        write_mr: MR,
        timing: TransferTimingStats,
    ) -> None:
        """Process batch entries."""
        t_loop_start = time.perf_counter()

        for entry in batch.entries:
            if entry.total_chunks == 1:
                # Zero-copy: just store reference to MR buffer location (no data copy!)
                t_store = time.perf_counter()
                self._store_tensor_reference(ckpt, entry, write_mr)
                timing.time_store_refs += time.perf_counter() - t_store
            else:
                # Multi-chunk: still need to reassemble (copies required)
                # Read chunk data from buffer
                t_mr = time.perf_counter()
                chunk_view = get_mr_numpy_view(write_mr, entry.size, entry.offset)
                timing.time_mr_reads += time.perf_counter() - t_mr

                key = (conn_id, entry.fqn)

                if key not in self._pending_chunks:
                    # Pre-allocate final array upfront (use zeros to pre-fault pages)
                    self._pending_chunks[key] = {
                        'buffer': np.zeros(entry.total_size, dtype=np.uint8),
                        'bytes_received': 0,
                        'metadata': entry,  # Keep first chunk's metadata (has shape, dtype, etc.)
                    }

                pending = self._pending_chunks[key]
                buf = pending['buffer']
                offset = pending['bytes_received']

                # Copy directly into pre-allocated buffer (single copy, no intermediate bytes)
                t_copy = time.perf_counter()
                buf[offset:offset + entry.size] = chunk_view
                timing.time_data_copy += time.perf_counter() - t_copy

                pending['bytes_received'] += entry.size

                logger.debug(
                    f"Buffered chunk {entry.chunk_index + 1}/{entry.total_chunks} "
                    f"for {entry.fqn} ({entry.size} bytes)"
                )

                # Check if complete
                if pending['bytes_received'] >= entry.total_size:
                    t_store = time.perf_counter()
                    self._store_item_direct(ckpt, pending['metadata'], pending['buffer'])
                    timing.time_store_refs += time.perf_counter() - t_store
                    del self._pending_chunks[key]

                    logger.debug(
                        f"Reassembled {entry.fqn}: {entry.total_chunks} chunks, "
                        f"{entry.total_size} bytes total"
                    )

        t_loop_end = time.perf_counter()
        logger.debug(
            f"Batch {batch.batch_index} async processing: "
            f"copy_loop={1000*(t_loop_end-t_loop_start):.1f}ms"
        )

    def _store_item_direct(self, ckpt: StoredCheckpoint, entry: ManifestEntry, data: np.ndarray) -> None:
        """Store item directly from numpy array (no copy).

        This is the optimized path that avoids extra memory copies.
        The data array is used directly without copying.
        """
        byte_size = entry.total_size if entry.total_size > 0 else entry.size

        if entry.is_tensor:
            header = TensorHeader(
                fqn=entry.fqn,
                shape=entry.shape,
                dtype=entry.dtype,
                numel=entry.numel,
                byte_size=byte_size,
                index=entry.index,
            )
            stored = StoredTensor(
                header=header,
                _data=data,  # NO .copy() - data is already our owned numpy array
            )
            ckpt.tensors[entry.fqn] = stored
            logger.debug(f"Stored tensor {entry.fqn}: {entry.shape}, {byte_size} bytes")
        else:
            header = BytesHeader(
                fqn=entry.fqn,
                byte_size=byte_size,
                index=entry.index,
            )
            stored = StoredBytes(
                header=header,
                data=bytes(data),  # Convert to bytes for non-tensor storage
            )
            ckpt.bytes_data[entry.fqn] = stored
            logger.debug(f"Stored bytes {entry.fqn}: {byte_size} bytes")

    def _store_tensor_reference(
        self,
        ckpt: StoredCheckpoint,
        entry: ManifestEntry,
        mr: MR,
    ) -> None:
        """Store tensor as zero-copy reference to MR buffer.

        No data is copied - StoredTensor.data property creates view on demand.
        For non-tensor bytes data, we still copy since bytes objects are immutable.
        """
        byte_size = entry.total_size if entry.total_size > 0 else entry.size

        if entry.is_tensor:
            # Verify data was actually received (quick integrity check)
            data_view = get_mr_numpy_view(mr, byte_size, entry.offset)

            # Quick check: sum first 1KB to detect if data is all zeros
            sample_size = min(1024, byte_size)
            sample = data_view[:sample_size]
            sample_sum = int(sample.sum())

            if sample_sum == 0 and byte_size > 0:
                logger.warning(
                    f"POSSIBLE DATA ISSUE: {entry.fqn} first {sample_size} bytes are all zeros! "
                    f"(shape={entry.shape}, total_size={byte_size})"
                )

            # Full verification mode: CRC32 checksum to verify ALL chunks arrived correctly
            if VERIFY_RECEIVED_DATA:
                import zlib
                # Use CRC32 on raw bytes for deterministic binary checksum
                checksum = zlib.crc32(bytes(data_view)) & 0xffffffff
                logger.info(
                    f"VERIFY: {entry.fqn}, size={byte_size}, crc32=0x{checksum:08x}"
                )

            # Also check if LAST 1KB is zeros (would indicate partial transfer)
            if byte_size > 1024:
                end_sample = data_view[-1024:]
                end_sum = int(end_sample.sum())
                if end_sum == 0 and sample_sum != 0:
                    logger.warning(
                        f"PARTIAL TRANSFER? {entry.fqn}: start non-zero but end is all zeros!"
                    )

            logger.debug(
                f"Stored tensor: {entry.fqn}, {entry.shape}, {byte_size} bytes, "
                f"sample_sum={sample_sum}"
            )

            header = TensorHeader(
                fqn=entry.fqn,
                shape=entry.shape,
                dtype=entry.dtype,
                numel=entry.numel,
                byte_size=byte_size,
                index=entry.index,
            )
            stored = StoredTensor(
                header=header,
                _mr=mr,
                _offset=entry.offset,
                _size=byte_size,
            )
            ckpt.tensors[entry.fqn] = stored
        else:
            # Non-tensor bytes: still need to copy (bytes are immutable)
            data = bytes(get_mr_numpy_view(mr, byte_size, entry.offset))
            header = BytesHeader(
                fqn=entry.fqn,
                byte_size=byte_size,
                index=entry.index,
            )
            stored = StoredBytes(
                header=header,
                data=data,  # data is already bytes
            )
            ckpt.bytes_data[entry.fqn] = stored
            logger.debug(f"Stored bytes {entry.fqn}: {byte_size} bytes")

    def _store_item(self, ckpt: StoredCheckpoint, entry: ManifestEntry, data: bytes) -> None:
        """Store a complete item (tensor or bytes) in the checkpoint.

        Legacy method that accepts bytes. For better performance, use
        _store_item_direct with a numpy array.
        """
        # Use total_size if available (for chunked items), otherwise use size
        byte_size = entry.total_size if entry.total_size > 0 else entry.size

        if entry.is_tensor:
            header = TensorHeader(
                fqn=entry.fqn,
                shape=entry.shape,
                dtype=entry.dtype,
                numel=entry.numel,
                byte_size=byte_size,
                index=entry.index,
            )
            stored = StoredTensor(
                header=header,
                _data=np.frombuffer(data, dtype=np.uint8).copy(),
            )
            ckpt.tensors[entry.fqn] = stored
            logger.debug(f"Stored tensor {entry.fqn}: {entry.shape}, {byte_size} bytes")
        else:
            header = BytesHeader(
                fqn=entry.fqn,
                byte_size=byte_size,
                index=entry.index,
            )
            stored = StoredBytes(
                header=header,
                data=data,
            )
            ckpt.bytes_data[entry.fqn] = stored
            logger.debug(f"Stored bytes {entry.fqn}: {byte_size} bytes")

    async def _handle_request_checkpoint(self, conn: PyverbsConnection, payload: bytes) -> None:
        """Handle REQUEST_CHECKPOINT message (for reading)."""
        req = CheckpointRequest.deserialize(payload)

        # Get requested or latest checkpoint
        ckpt_id = req.checkpoint_id or self.latest_checkpoint_id
        if not ckpt_id:
            await self._send_error(conn, "No checkpoints available")
            return

        ckpt = self._checkpoints.get(ckpt_id)
        if not ckpt:
            await self._send_error(conn, f"Checkpoint not found: {ckpt_id}")
            return

        # Send checkpoint info
        await self._send_message(conn, MessageType.CHECKPOINT_INFO, ckpt.metadata.serialize())
        logger.info(f"Serving checkpoint: {ckpt_id}")

    async def _handle_request_tensor(self, conn: PyverbsConnection, payload: bytes) -> None:
        """Handle REQUEST_TENSOR message (for both tensor and bytes data)."""
        req = TensorRequest.deserialize(payload)

        ckpt = self._checkpoints.get(req.checkpoint_id)
        if not ckpt:
            await self._send_error(conn, f"Checkpoint not found: {req.checkpoint_id}")
            return

        # Check if it's tensor data
        stored_tensor = ckpt.tensors.get(req.fqn)
        if stored_tensor:
            await self._send_message(conn, MessageType.TENSOR_RESPONSE, stored_tensor.header.serialize())
            await conn.send(bytes(stored_tensor.data))
            logger.debug(f"Sent tensor {req.fqn}: {stored_tensor.header.byte_size} bytes")
            return

        # Check if it's bytes data
        stored_bytes = ckpt.bytes_data.get(req.fqn)
        if stored_bytes:
            await self._send_message(conn, MessageType.BYTES_RESPONSE, stored_bytes.header.serialize())
            await conn.send(stored_bytes.data)
            logger.debug(f"Sent bytes {req.fqn}: {stored_bytes.header.byte_size} bytes")
            return

        await self._send_error(conn, f"Data not found: {req.fqn}")

    async def _handle_request_metadata(self, conn: PyverbsConnection, payload: bytes) -> None:
        """Handle REQUEST_METADATA message."""
        # Find the checkpoint (assume current connection context)
        # For simplicity, send latest checkpoint's metadata
        ckpt = self._checkpoints.get(self.latest_checkpoint_id)
        if not ckpt:
            await self._send_error(conn, "No checkpoint available")
            return

        await self._send_message(conn, MessageType.METADATA_RESPONSE, ckpt.dcp_metadata_bytes)

    async def _handle_begin_checkpoint_group(self, conn: PyverbsConnection, conn_id: int, payload: bytes) -> None:
        """Handle BEGIN_CHECKPOINT_GROUP message."""
        group_meta = CheckpointGroupMetadata.deserialize(payload)
        logger.info(
            f"Beginning checkpoint group: {group_meta.group_id} "
            f"(expecting {group_meta.expected_shards} shards)"
        )

        # Create or get existing group
        if group_meta.group_id in self._pending_groups:
            group = self._pending_groups[group_meta.group_id]
        else:
            group = StoredCheckpointGroup(metadata=group_meta)
            self._pending_groups[group_meta.group_id] = group
            self._group_completion_events[group_meta.group_id] = asyncio.Event()

        await self._send_ack(conn)

    async def _handle_checkpoint_shard(self, conn: PyverbsConnection, conn_id: int, payload: bytes) -> None:
        """Handle CHECKPOINT_SHARD message (indicates this checkpoint is part of a group)."""
        shard_info = ShardInfo.deserialize(payload)

        # Get or create the group
        if shard_info.group_id not in self._pending_groups:
            # Auto-create group if not explicitly begun
            group_meta = CheckpointGroupMetadata(
                group_id=shard_info.group_id,
                total_ranks=shard_info.total_shards,
                expected_shards=shard_info.total_shards,
                checkpoint_id=shard_info.group_id,
                timestamp=time.time(),
            )
            group = StoredCheckpointGroup(metadata=group_meta)
            self._pending_groups[shard_info.group_id] = group
            self._group_completion_events[shard_info.group_id] = asyncio.Event()

        # Associate this connection with the shard
        # The actual checkpoint will come via normal BEGIN_CHECKPOINT/END_CHECKPOINT flow
        self._connection_groups[conn_id] = (shard_info.group_id, shard_info.rank)

        logger.debug(
            f"Checkpoint shard {shard_info.rank}/{shard_info.total_shards} "
            f"for group {shard_info.group_id}"
        )

        await self._send_ack(conn)

    async def _handle_end_checkpoint_group(self, conn: PyverbsConnection, conn_id: int, payload: bytes) -> None:
        """Handle END_CHECKPOINT_GROUP message."""
        group_meta = CheckpointGroupMetadata.deserialize(payload)

        group = self._pending_groups.get(group_meta.group_id)
        if not group:
            await self._send_error(conn, f"Group not found: {group_meta.group_id}")
            return

        # Update metadata and mark complete
        group.metadata = group_meta
        group.complete = True

        # Move to stored groups
        self._checkpoint_groups[group_meta.group_id] = group
        del self._pending_groups[group_meta.group_id]

        # Signal completion
        if group_meta.group_id in self._group_completion_events:
            self._group_completion_events[group_meta.group_id].set()

        # Evict old groups if needed
        while len(self._checkpoint_groups) > self.max_checkpoints:
            oldest_id, oldest = self._checkpoint_groups.popitem(last=False)
            logger.info(
                f"Evicted old checkpoint group: {oldest_id} ({oldest.size_bytes / 1e9:.2f} GB)"
            )

        logger.info(
            f"Checkpoint group complete: {group_meta.group_id} - "
            f"{len(group.shards)} shards, {group.size_bytes / 1e9:.2f} GB"
        )
        await self._send_ack(conn)

    async def _handle_group_status(self, conn: PyverbsConnection, payload: bytes) -> None:
        """Handle GROUP_STATUS query."""
        group_meta = CheckpointGroupMetadata.deserialize(payload)

        group = (
            self._checkpoint_groups.get(group_meta.group_id)
            or self._pending_groups.get(group_meta.group_id)
        )

        if not group:
            await self._send_error(conn, f"Group not found: {group_meta.group_id}")
            return

        # Send back updated metadata
        await self._send_message(conn, MessageType.CHECKPOINT_INFO, group.metadata.serialize())

    async def _send_message(self, conn: PyverbsConnection, msg_type: MessageType, payload: bytes) -> None:
        """Send a protocol message over TCP control channel."""
        await conn.send_control_message(msg_type, payload)

    async def _send_ack(self, conn: PyverbsConnection) -> None:
        """Send ACK message over TCP."""
        await conn.send_control_message(MessageType.ACK, b"")

    async def _send_batch_ack(self, conn: PyverbsConnection) -> None:
        """Send BATCH_ACK message over TCP."""
        await conn.send_control_message(MessageType.BATCH_ACK, b"")

    async def _send_error(self, conn: PyverbsConnection, error_msg: str) -> None:
        """Send ERROR message over TCP."""
        await conn.send_control_message(MessageType.ERROR, error_msg.encode())


def main():
    """CLI entry point for checkpoint server."""
    parser = argparse.ArgumentParser(description="RDMA Checkpoint Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=13337, help="Port to listen on")
    parser.add_argument("--max-checkpoints", type=int, default=2,
                        help="Max checkpoints to keep in memory")
    parser.add_argument("--device", type=str, default=None,
                        help="RDMA device name (e.g., mlx5_0). Can also set RDMA_DEVICE env var.")
    parser.add_argument("--gid-index", type=int, default=0,
                        help="GID index (default: 0). Can also set RDMA_GID_INDEX env var.")
    parser.add_argument("--write-buffer-size", type=int, default=DEFAULT_WRITE_BUFFER_SIZE,
                        help=f"Write buffer size in bytes for RDMA Write (default: {DEFAULT_WRITE_BUFFER_SIZE // (1024**3)}GB)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    server = CheckpointServer(
        host=args.host,
        port=args.port,
        max_checkpoints=args.max_checkpoints,
        device_name=args.device,
        gid_index=args.gid_index,
        write_buffer_size=args.write_buffer_size,
    )

    # Handle signals
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(server.stop()))

    try:
        loop.run_until_complete(server.start())
    finally:
        loop.close()


if __name__ == "__main__":
    main()
