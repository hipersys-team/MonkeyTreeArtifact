"""RDMA-based StorageWriter for PyTorch DCP."""

from __future__ import annotations

import asyncio
import io
import time
from os import PathLike
from typing import Any, Union
import logging

import torch
from torch.distributed.checkpoint import StorageWriter
from torch.distributed.checkpoint.planner import SavePlan, SavePlanner, WriteItem
from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex
from torch.distributed.checkpoint.storage import WriteResult
from torch.futures import Future

from rdma_checkpoint.protocol import (
    MessageType,
    TensorHeader,
    BytesHeader,
    RDMAStorageInfo,
    CheckpointMetadata,
    ShardInfo,
    MRInfo,
    ManifestEntry,
    BatchManifest,
    MANIFEST_RESERVED_SIZE,
)
from rdma_checkpoint.pyverbs_transport import (
    PyverbsClient,
    PyverbsConnection,
    TransportConfig,
    check_gpudirect_support,
)

logger = logging.getLogger(__name__)

# Environment variable to enable full GPU Direct verification (copies to CPU for checksum)
import os
VERIFY_GPU_DIRECT = os.environ.get("RDMA_VERIFY_GPUDIRECT", "").lower() in ("1", "true", "yes")


class RDMACheckpointWriter(StorageWriter):
    """
    PyTorch DCP StorageWriter that sends checkpoints over RDMA via pyverbs.

    Uses pyverbs (rdma-core) for RDMA transport. GPU tensors are copied to CPU
    before transmission.

    Example:
        writer = RDMACheckpointWriter("192.0.2.2", 13337)
        dcp.save(state_dict, storage_writer=writer)
    """

    def __init__(
        self,
        remote_host: str,
        remote_port: int = 13337,
        checkpoint_id: str | None = None,
        group_id: str | None = None,
        rank: int | None = None,
        world_size: int | None = None,
        device_name: str | None = None,
        gid_index: int = 0,
        pipeline_depth: int = 32,
        chunk_size: int = 1024 * 1024,  # 1MB chunks
        staging_buffer_size: int = 64 * 1024 * 1024,  # 64MB pinned staging buffer
    ):
        self.remote_host = remote_host
        self.remote_port = remote_port
        self.checkpoint_id = checkpoint_id or f"ckpt_{int(time.time() * 1000)}"
        self.group_id = group_id
        self.rank = rank
        self.world_size = world_size
        self.device_name = device_name
        self.gid_index = gid_index
        self.pipeline_depth = pipeline_depth
        self.chunk_size = chunk_size
        self.staging_buffer_size = staging_buffer_size

        self._client: PyverbsClient | None = None
        self._conn: PyverbsConnection | None = None
        self._staging_addr: int = 0
        self._staging_mr = None  # MR type from pyverbs
        self._tensor_headers: list[TensorHeader] = []
        self._bytes_written = 0
        self._loop = None
        self._existing_loop = False

        # RDMA Write state
        self._remote_mr: MRInfo | None = None
        self._manifest_entries: list[ManifestEntry] = []
        self._current_offset: int = MANIFEST_RESERVED_SIZE  # Reserve space for manifest

        # GPU Direct RDMA support (zero-copy from GPU memory)
        # Can be disabled via environment variable for debugging
        import os
        if os.environ.get("RDMA_DISABLE_GPUDIRECT", "").lower() in ("1", "true", "yes"):
            self._use_gpudirect = False
            logger.info("GPU Direct RDMA disabled via RDMA_DISABLE_GPUDIRECT env var")
        else:
            self._use_gpudirect = check_gpudirect_support()
            if self._use_gpudirect:
                logger.info("GPU Direct RDMA enabled - zero-copy transfers from GPU")
            else:
                logger.info("GPU Direct RDMA not available - using CPU copy path")

    def _run_async(self, coro):
        """Run an async coroutine, handling both existing and new event loops."""
        if self._existing_loop:
            # We're inside an async context, need to run in a thread
            import threading

            result = [None]
            exception = [None]

            def run_in_new_loop():
                try:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    result[0] = loop.run_until_complete(coro)
                    loop.close()
                except Exception as e:
                    exception[0] = e

            thread = threading.Thread(target=run_in_new_loop)
            thread.start()
            thread.join()

            if exception[0]:
                raise exception[0]
            return result[0]
        else:
            # No existing loop, use the one we created
            return self._loop.run_until_complete(coro)

    def reset(self, checkpoint_id: str | None = None) -> StorageWriter:
        """Reset for a new checkpoint."""
        self.checkpoint_id = checkpoint_id or f"ckpt_{int(time.time() * 1000)}"
        self._tensor_headers = []
        self._bytes_written = 0
        self._remote_mr = None
        self._manifest_entries = []
        self._current_offset = MANIFEST_RESERVED_SIZE
        return self

    def set_up_storage_writer(self, is_coordinator: bool) -> None:
        """Called before checkpoint begins."""
        # Check if there's already a running event loop
        try:
            self._loop = asyncio.get_running_loop()
            self._existing_loop = True
        except RuntimeError:
            # No running loop, create a new one
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            self._existing_loop = False

        async def connect():
            # Create pyverbs client and connect (TCP + RDMA)
            config = TransportConfig(
                device_name=self.device_name,
                gid_index=self.gid_index,
            )
            self._client = PyverbsClient(
                host=self.remote_host,
                port=self.remote_port,
                config=config,
            )
            self._conn = await self._client.connect_async()

            # Allocate pre-registered staging MR for zero-copy RDMA writes
            try:
                self._staging_addr, self._staging_mr = self._conn.allocate_staging_mr(
                    self.staging_buffer_size
                )
                logger.info(f"Allocated {self.staging_buffer_size / 1e6:.1f} MB staging MR")
            except Exception as e:
                logger.warning(f"Failed to allocate staging MR: {e}, using fallback")
                self._staging_addr = 0
                self._staging_mr = None

            # Send BEGIN_CHECKPOINT over TCP (triggers server to send MR_INFO)
            meta = CheckpointMetadata(
                checkpoint_id=self.checkpoint_id,
                timestamp=time.time(),
                tensor_count=0,  # Will be updated in finish()
                total_bytes=0,
            )
            await self._send_message(MessageType.BEGIN_CHECKPOINT, meta.serialize())

            # Receive MR_INFO over TCP (truly non-blocking!)
            msg_type, payload = await self._conn.recv_control_message()

            if msg_type == MessageType.ERROR:
                raise RuntimeError(f"Server error: {payload.decode()}")
            elif msg_type != MessageType.MR_INFO:
                raise RuntimeError(f"Expected MR_INFO, got {msg_type}")

            self._remote_mr = MRInfo.deserialize(payload)
            self._conn.set_remote_mr(self._remote_mr)
            logger.debug(
                f"Received MR info: addr=0x{self._remote_mr.addr:x}, "
                f"rkey={self._remote_mr.rkey}, size={self._remote_mr.size}"
            )

            # If this is part of a checkpoint group, send shard info
            if self.group_id is not None:
                if self.rank is None or self.world_size is None:
                    raise ValueError(
                        "rank and world_size must be provided when using group_id"
                    )

                shard_info = ShardInfo(
                    rank=self.rank,
                    shard_index=self.rank,
                    total_shards=self.world_size,
                    group_id=self.group_id,
                )
                await self._send_message(MessageType.CHECKPOINT_SHARD, shard_info.serialize())
                await self._wait_ack()

                logger.info(
                    f"Checkpoint shard {self.rank}/{self.world_size} for group {self.group_id}"
                )

        # Run the connect coroutine
        self._run_async(connect())
        logger.info(f"Connected to checkpoint server at {self.remote_host}:{self.remote_port}")

    def prepare_local_plan(self, plan: SavePlan) -> SavePlan:
        """Prepare local save plan - no modifications needed."""
        logger.info(f"prepare_local_plan() called")
        return plan

    def prepare_global_plan(self, plans: list[SavePlan]) -> list[SavePlan]:
        """Prepare global plan across all ranks."""
        logger.info(f"prepare_global_plan() called with {len(plans)} plans")
        return plans

    def write_data(
        self,
        plan: SavePlan,
        planner: SavePlanner,
    ) -> Future[list[WriteResult]]:
        """Write checkpoint data over RDMA using batched streaming.

        Supports items larger than buffer via automatic chunking. Large items
        are split across multiple batches and reassembled on the server.
        """
        logger.info(f"write_data() called with {len(plan.items)} items")
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        fut = Future()

        def _write_sync():
            from math import ceil
            import ctypes as ct

            logger.info(f"_write_sync started, processing {len(plan.items)} items")

            results = []

            # Sync GPU once before transfer (ensures all tensors are ready for RDMA)
            # This replaces per-tensor sync in post_rdma_write_gpu_direct_pipelined()
            if self._use_gpudirect:
                torch.cuda.synchronize()
                logger.debug("CUDA synchronized before GPU Direct transfer")

            writes_posted = 0
            writes_completed = 0

            # GPU Direct pipelining: separate tracking for GPU writes
            gpu_writes_posted = 0
            gpu_writes_completed = 0

            # Batch tracking
            batch_entries = []
            batch_size = 0
            batch_index = 0
            usable_buffer = self._remote_mr.size - MANIFEST_RESERVED_SIZE

            # Transfer path counters
            gpu_direct_count = 0
            gpu_direct_bytes = 0
            staging_count = 0
            staging_bytes = 0
            cpu_copy_count = 0
            cpu_copy_bytes = 0

            def flush_batch(is_final=False):
                """Flush current batch and reset buffer for reuse."""
                nonlocal batch_entries, batch_size, batch_index
                nonlocal writes_completed, writes_posted
                nonlocal gpu_writes_posted, gpu_writes_completed

                # Drain ALL pending completions from the shared CQ at once.
                # This fixes a race condition where GPU Direct writes and regular
                # writes are interleaved - both poll from the same send CQ, so
                # completions can get mixed up if drained separately.
                pending_gpu = gpu_writes_posted - gpu_writes_completed
                pending_regular = writes_posted - writes_completed

                if pending_gpu > 0 or pending_regular > 0:
                    self._conn.drain_all_completions(
                        pending_gpu, pending_regular, timeout_ms=30000
                    )

                # Update counters (all drained)
                gpu_writes_completed = gpu_writes_posted
                writes_completed = writes_posted

                # Send batch and wait for ACK
                if batch_entries:
                    self._flush_batch(batch_index, batch_entries, batch_size, is_final=is_final)
                    batch_index += 1

                # Reset for buffer reuse
                self._current_offset = MANIFEST_RESERVED_SIZE
                batch_entries = []
                batch_size = 0
                writes_posted = 0
                writes_completed = 0
                # GPU writes reset - MRs already cleaned up by drain_all_completions
                gpu_writes_posted = 0
                gpu_writes_completed = 0

            def drain_pending_gpu_writes():
                """Drain all pending GPU Direct writes before posting regular writes.

                This prevents shared CQ race conditions where poll_write_completions()
                could consume GPU Direct completions (or vice versa), causing MR cleanup
                corruption and lost completions.
                """
                nonlocal gpu_writes_posted, gpu_writes_completed
                pending_gpu = gpu_writes_posted - gpu_writes_completed
                if pending_gpu > 0:
                    self._conn.drain_all_completions(pending_gpu, 0, timeout_ms=30000)
                    gpu_writes_completed = gpu_writes_posted

            for idx, write_item in enumerate(plan.items):
                # Resolve the data (can be Tensor or BytesIO)
                logger.debug(f"Processing item {idx}/{len(plan.items)}: {write_item.index.fqn}")
                data = planner.resolve_data(write_item)
                fqn = str(write_item.index.fqn)

                # Prepare data bytes and metadata
                gpu_tensor = None  # Track GPU tensor for GPU Direct path
                use_staging = False  # Track if we should use zero-copy staging MR path
                tensor_for_staging = None  # Original tensor for staging MR copy

                if isinstance(data, torch.Tensor):
                    # TENSOR PATH
                    if not data.is_contiguous():
                        data = data.contiguous()

                    is_tensor = True
                    shape = tuple(data.shape)
                    dtype = str(data.dtype)
                    numel = data.numel()
                    total_item_size = numel * data.element_size()

                    # Try GPU Direct RDMA first (zero-copy from GPU)
                    if self._use_gpudirect and data.is_cuda:
                        # Zero-copy path: RDMA reads directly from GPU memory
                        data_bytes = None
                        gpu_tensor = data  # Keep on GPU
                        gpu_direct_count += 1
                        gpu_direct_bytes += total_item_size
                    elif self._staging_addr != 0:
                        # ZERO-COPY STAGING PATH: Copy directly to staging MR, no tobytes()
                        data_bytes = None
                        use_staging = True
                        tensor_for_staging = data
                        staging_count += 1
                        staging_bytes += total_item_size
                    else:
                        # Fallback: standard CPU copy path with tobytes()
                        if data.is_cuda:
                            data = data.cpu()
                        # View as uint8 to handle dtypes numpy doesn't support (bfloat16)
                        data_bytes = data.view(torch.uint8).numpy().tobytes()
                        total_item_size = len(data_bytes)
                        cpu_copy_count += 1
                        cpu_copy_bytes += total_item_size

                    header = TensorHeader(
                        fqn=fqn,
                        shape=shape,
                        dtype=dtype,
                        numel=numel,
                        byte_size=total_item_size,
                        index=idx,
                    )
                    self._tensor_headers.append(header)
                else:
                    # BYTES PATH (BytesIO or bytes-like)
                    if isinstance(data, io.BytesIO):
                        data_bytes = data.getvalue()
                    else:
                        data_bytes = bytes(data) if not isinstance(data, bytes) else data

                    is_tensor = False
                    shape, dtype, numel = (), "", 0
                    total_item_size = len(data_bytes)

                # total_item_size is already set in tensor path
                total_chunks = max(1, ceil(total_item_size / usable_buffer))

                # Write item in chunks (may span multiple batches)
                bytes_written = 0
                chunk_idx = 0

                # GPU DIRECT PATH: Write entire tensor directly from GPU memory
                if gpu_tensor is not None:
                    # Calculate available space in current batch
                    current_batch_used = self._current_offset - MANIFEST_RESERVED_SIZE
                    available = usable_buffer - current_batch_used

                    # For GPU Direct, we write the entire tensor at once
                    # If it doesn't fit in current batch, flush first
                    if available < total_item_size:
                        flush_batch(is_final=False)

                    # Create manifest entry for the tensor
                    entry = ManifestEntry(
                        fqn=fqn,
                        offset=self._current_offset,
                        size=total_item_size,
                        is_tensor=is_tensor,
                        shape=shape,
                        dtype=dtype,
                        numel=numel,
                        index=idx,
                        chunk_index=0,
                        total_chunks=1,
                        total_size=total_item_size,
                    )
                    self._manifest_entries.append(entry)
                    batch_entries.append(entry)

                    # Maintain GPU pipeline depth before posting
                    while gpu_writes_posted - gpu_writes_completed >= self.pipeline_depth:
                        completed = self._conn.poll_and_cleanup_gpu_writes(8)
                        gpu_writes_completed += completed

                    # Log data integrity info for debugging GPU Direct issues
                    if logger.isEnabledFor(logging.DEBUG):
                        # Sample first few values for verification
                        flat = gpu_tensor.view(-1)[:min(4, gpu_tensor.numel())]
                        sample_vals = [f'{v:.6f}' for v in flat.tolist()]
                        logger.debug(
                            f"GPU Direct write: {fqn}, shape={shape}, "
                            f"size={total_item_size}, sample=[{', '.join(sample_vals)}]"
                        )

                    # Optional full verification mode (copies to CPU - slow but thorough)
                    if VERIFY_GPU_DIRECT:
                        import zlib
                        cpu_copy = gpu_tensor.detach().cpu()
                        # Use CRC32 on raw bytes for deterministic binary checksum
                        # View as uint8 to handle dtypes numpy doesn't support (bfloat16)
                        checksum = zlib.crc32(cpu_copy.view(torch.uint8).numpy().tobytes()) & 0xffffffff
                        logger.info(
                            f"GPU Direct verify: {fqn}, shape={shape}, "
                            f"size={total_item_size}, crc32=0x{checksum:08x}"
                        )

                    # Post GPU Direct RDMA Write using pipelined method (non-blocking)
                    # Enables cross-tensor pipelining: can post next tensor while this one
                    # is still in flight. MR cleanup handled by poll_and_cleanup_gpu_writes.
                    num_writes = self._conn.post_rdma_write_gpu_direct_pipelined(
                        gpu_tensor, self._current_offset
                    )
                    gpu_writes_posted += num_writes

                    self._current_offset += total_item_size
                    batch_size += total_item_size
                    bytes_written = total_item_size

                elif use_staging and self._staging_mr is not None:
                    # ZERO-COPY STAGING PATH: Write through pre-registered staging MR
                    # This eliminates the mr.write() memcpy - data goes directly to MR memory
                    # Note: pyverbs CMID.post_write() doesn't support local offsets, so we
                    # must always write to offset 0 and sync after each chunk.

                    # Drain any pending GPU writes first to prevent shared CQ race
                    drain_pending_gpu_writes()

                    staging_chunk_size = min(self.staging_buffer_size, usable_buffer)

                    # Recalculate total_chunks based on actual staging chunk size
                    # (original calculation used usable_buffer, but staging uses smaller chunks)
                    total_chunks = max(1, ceil(total_item_size / staging_chunk_size))

                    # Ensure items with total_chunks=1 fit in current batch
                    # (avoids actual chunk count exceeding total_chunks due to limited available space)
                    current_batch_used = self._current_offset - MANIFEST_RESERVED_SIZE
                    available = usable_buffer - current_batch_used
                    if total_chunks == 1 and available < total_item_size:
                        flush_batch(is_final=False)

                    while bytes_written < total_item_size:
                        # Calculate available space in current batch
                        current_batch_used = self._current_offset - MANIFEST_RESERVED_SIZE
                        available = usable_buffer - current_batch_used

                        # Flush if batch is full (no space for any data)
                        if available <= 0:
                            flush_batch(is_final=False)
                            available = usable_buffer

                        # Determine chunk size (limited by staging buffer AND available batch space)
                        remaining = total_item_size - bytes_written
                        rdma_chunk_size = min(remaining, available, self.staging_buffer_size)

                        # Create manifest entry for this chunk
                        entry = ManifestEntry(
                            fqn=fqn,
                            offset=self._current_offset,
                            size=rdma_chunk_size,
                            is_tensor=is_tensor,
                            shape=shape if chunk_idx == 0 else (),
                            dtype=dtype if chunk_idx == 0 else "",
                            numel=numel if chunk_idx == 0 else 0,
                            index=idx,
                            chunk_index=chunk_idx,
                            total_chunks=total_chunks,
                            total_size=total_item_size,
                        )
                        self._manifest_entries.append(entry)
                        batch_entries.append(entry)

                        # Copy data to staging MR memory at offset 0 (always)
                        logger.debug(f"Staging copy: {rdma_chunk_size} bytes, is_cuda={tensor_for_staging.is_cuda}")
                        staging_dest = self._staging_addr
                        if tensor_for_staging.is_cuda:
                            # GPU path: slice tensor, create staging view, DMA copy
                            elem_size = tensor_for_staging.element_size()
                            start_elem = bytes_written // elem_size
                            end_elem = (bytes_written + rdma_chunk_size) // elem_size
                            src_slice = tensor_for_staging.view(-1)[start_elem:end_elem]

                            # Create torch tensor view over staging MR memory
                            staging_view = torch.frombuffer(
                                (ct.c_char * rdma_chunk_size).from_address(staging_dest),
                                dtype=torch.uint8
                            ).view(src_slice.dtype)[:src_slice.numel()]
                            staging_view.copy_(src_slice)  # GPU -> staging MR (fast DMA)
                        else:
                            # CPU path: direct memcpy to staging MR
                            # View as uint8 first to handle dtypes numpy doesn't support (bfloat16)
                            flat_tensor = tensor_for_staging.view(-1)
                            # Use view with torch.uint8 to reinterpret bytes, then convert to numpy
                            num_bytes = flat_tensor.numel() * flat_tensor.element_size()
                            src_array = flat_tensor.view(torch.uint8).numpy()
                            src_ptr = src_array[bytes_written:bytes_written + rdma_chunk_size].ctypes.data
                            ct.memmove(staging_dest, src_ptr, rdma_chunk_size)

                        # Post RDMA write from staging MR - NO mr.write() copy!
                        logger.debug(f"Posting RDMA write: {rdma_chunk_size} bytes to offset {self._current_offset}")
                        self._conn.post_rdma_write_from_staging(
                            length=rdma_chunk_size,
                            remote_offset=self._current_offset,
                        )
                        writes_posted += 1
                        logger.debug(f"RDMA write posted, waiting for completion...")

                        # Must wait for completion before reusing staging buffer
                        # (pyverbs doesn't support local offsets for circular buffer)
                        poll_attempts = 0
                        while writes_posted > writes_completed:
                            completed = self._conn.poll_write_completions(
                                writes_posted - writes_completed
                            )
                            writes_completed += completed
                            poll_attempts += 1
                            if poll_attempts % 100000 == 0:
                                logger.warning(f"Still waiting for completion after {poll_attempts} polls...")
                        logger.debug(f"Completion received after {poll_attempts} polls")

                        self._current_offset += rdma_chunk_size
                        batch_size += rdma_chunk_size
                        bytes_written += rdma_chunk_size
                        chunk_idx += 1

                        if total_chunks > 1:
                            logger.debug(
                                f"Item {fqn}: chunk {chunk_idx}/{total_chunks}, "
                                f"{rdma_chunk_size} bytes (staging MR), batch {batch_index}"
                            )

                else:
                    # FALLBACK CPU PATH: Write data_bytes in chunks with mr.write() copy

                    # Drain any pending GPU writes first to prevent shared CQ race
                    drain_pending_gpu_writes()

                    # Use memoryview for zero-copy slicing (avoids creating new bytes objects)
                    data_view = memoryview(data_bytes)

                    # Ensure items with total_chunks=1 fit in current batch
                    # (avoids actual chunk count exceeding total_chunks due to limited available space)
                    current_batch_used = self._current_offset - MANIFEST_RESERVED_SIZE
                    available = usable_buffer - current_batch_used
                    if total_chunks == 1 and available < total_item_size:
                        flush_batch(is_final=False)

                    while bytes_written < total_item_size:
                        # Calculate available space in current batch
                        current_batch_used = self._current_offset - MANIFEST_RESERVED_SIZE
                        available = usable_buffer - current_batch_used

                        # Flush if batch is full (no space for any data)
                        if available <= 0:
                            flush_batch(is_final=False)
                            available = usable_buffer

                        # Determine chunk size for this batch
                        remaining = total_item_size - bytes_written
                        chunk_size = min(remaining, available)

                        # Create manifest entry for this chunk
                        entry = ManifestEntry(
                            fqn=fqn,
                            offset=self._current_offset,
                            size=chunk_size,
                            is_tensor=is_tensor,
                            # Only include shape/dtype/numel on first chunk
                            shape=shape if chunk_idx == 0 else (),
                            dtype=dtype if chunk_idx == 0 else "",
                            numel=numel if chunk_idx == 0 else 0,
                            index=idx,
                            chunk_index=chunk_idx,
                            total_chunks=total_chunks,
                            total_size=total_item_size,
                        )
                        self._manifest_entries.append(entry)
                        batch_entries.append(entry)

                        # Write chunk data via RDMA Write with pipelining
                        # memoryview slicing is zero-copy (no allocation)
                        chunk_data = data_view[bytes_written:bytes_written + chunk_size]
                        write_offset = 0
                        while write_offset < len(chunk_data):
                            write_chunk = chunk_data[write_offset:write_offset + self.chunk_size]

                            # Maintain pipeline depth - drain if at max (batch poll for efficiency)
                            while writes_posted - writes_completed >= self.pipeline_depth:
                                completed = self._conn.poll_write_completions(8)
                                writes_completed += completed

                            # Post RDMA Write (with mr.write() copy)
                            self._conn.post_rdma_write(write_chunk, self._current_offset + write_offset)
                            writes_posted += 1
                            write_offset += len(write_chunk)

                        # For non-tensor bytes data, wait for completion before proceeding
                        # to prevent MR buffer overwrite race condition
                        if not is_tensor:
                            while writes_posted > writes_completed:
                                completed = self._conn.poll_write_completions(
                                    writes_posted - writes_completed
                                )
                                writes_completed += completed

                        self._current_offset += chunk_size
                        batch_size += chunk_size
                        bytes_written += chunk_size
                        chunk_idx += 1

                    # Verify chunk count matches expectation
                    if chunk_idx != total_chunks:
                        logger.warning(
                            f"CHUNK MISMATCH {fqn}: wrote {chunk_idx} chunks but total_chunks={total_chunks}"
                        )

                # Storage metadata (uses total item size)
                storage_info = RDMAStorageInfo(
                    fqn=fqn,
                    index=idx,
                    byte_size=total_item_size,
                    checkpoint_id=self.checkpoint_id,
                )

                self._bytes_written += total_item_size
                results.append(
                    WriteResult(
                        index=write_item.index,
                        size_in_bytes=total_item_size,
                        storage_data=storage_info,
                    )
                )

            # Flush final batch
            flush_batch(is_final=True)

            # Log transfer path summary
            total_tensors = gpu_direct_count + staging_count + cpu_copy_count
            if total_tensors > 0:
                summary_parts = []
                if gpu_direct_count > 0:
                    summary_parts.append(
                        f"GPU Direct: {gpu_direct_count} tensors ({gpu_direct_bytes / 1e6:.1f} MB) - CUDA sync enabled"
                    )
                if staging_count > 0:
                    summary_parts.append(
                        f"Staging: {staging_count} tensors ({staging_bytes / 1e6:.1f} MB)"
                    )
                if cpu_copy_count > 0:
                    summary_parts.append(
                        f"CPU copy: {cpu_copy_count} tensors ({cpu_copy_bytes / 1e6:.1f} MB)"
                    )
                logger.info(f"Transfer paths: {', '.join(summary_parts)}")
                if VERIFY_GPU_DIRECT and gpu_direct_count > 0:
                    logger.info("GPU Direct verification mode ENABLED (checksums logged)")

            return results

        try:
            # Run synchronously in executor to avoid blocking event loop
            if self._existing_loop:
                import threading
                result = [None]
                exception = [None]

                def run():
                    try:
                        result[0] = _write_sync()
                    except Exception as e:
                        exception[0] = e

                thread = threading.Thread(target=run)
                thread.start()
                thread.join()

                if exception[0]:
                    raise exception[0]
                results = result[0]
            else:
                results = _write_sync()

            fut.set_result(results)
        except Exception as e:
            fut.set_exception(e)

        return fut

    def finish(
        self,
        metadata: Metadata,
        results: list[list[WriteResult]],
    ) -> None:
        """Finalize the checkpoint."""

        async def _finish_async():
            # Send DCP metadata over TCP
            # Serialize via torch.save to BytesIO
            buf = io.BytesIO()
            torch.save(metadata, buf)
            await self._send_message(MessageType.METADATA, buf.getvalue())
            await self._wait_ack()

            # Send END_CHECKPOINT with final stats over TCP
            final_meta = CheckpointMetadata(
                checkpoint_id=self.checkpoint_id,
                timestamp=time.time(),
                tensor_count=len(self._tensor_headers),
                total_bytes=self._bytes_written,
                tensor_headers=self._tensor_headers,
            )
            await self._send_message(MessageType.END_CHECKPOINT, final_meta.serialize())
            await self._wait_ack()

            # Close connection
            if self._conn:
                await self._conn.close()
                self._conn = None
            if self._client:
                self._client.close()
                self._client = None

        # Run async part
        self._run_async(_finish_async())

        # Only clean up if we created our own loop
        if not self._existing_loop:
            # Cancel pending tasks gracefully to avoid "Task was destroyed but pending" error
            pending = asyncio.all_tasks(self._loop)
            for task in pending:
                task.cancel()

            # Wait for cancellations to complete
            if pending:
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

            # Close loop
            self._loop.close()
            self._loop = None

        logger.info(
            f"Checkpoint {self.checkpoint_id} complete: "
            f"{len(self._tensor_headers)} tensors, {self._bytes_written / 1e9:.2f} GB"
        )

    async def _send_message(self, msg_type: MessageType, payload: bytes) -> None:
        """Send a protocol message over TCP control channel."""
        await self._conn.send_control_message(msg_type, payload)

    async def _send_tensor(self, tensor: torch.Tensor) -> None:
        """
        Send tensor data over RDMA.

        Always copies GPU tensors to CPU before sending (no GDR support).
        """
        # Ensure contiguous
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()

        # Always move to CPU (no GDR support with pyverbs)
        if tensor.is_cuda:
            tensor = tensor.cpu()

        # Convert to bytes and send
        # View as uint8 to handle dtypes numpy doesn't support (bfloat16)
        data = tensor.view(torch.uint8).numpy().tobytes()
        await self._conn.send(data)

    async def _send_bytes(self, data: bytes) -> None:
        """Send raw bytes data over RDMA."""
        await self._conn.send(data)

    async def _wait_ack(self) -> None:
        """Wait for ACK from server over TCP."""
        msg_type, payload = await self._conn.recv_control_message()

        if msg_type == MessageType.ERROR:
            raise RuntimeError(f"Server error: {payload.decode()}")
        elif msg_type != MessageType.ACK:
            raise RuntimeError(f"Unexpected message type: {msg_type}")

    def _drain_write_completions(self) -> None:
        """Drain all pending RDMA Write completions."""
        while True:
            completed = self._conn.poll_write_completions(self.pipeline_depth)
            if completed == 0:
                break

    def _flush_batch(self, batch_index: int, entries: list[ManifestEntry], batch_size: int, is_final: bool) -> None:
        """Send batch manifest and wait for ACK.

        IMPORTANT: We MUST wait for ACK on ALL batches, not just the final one.
        The server reads data from the MR buffer after receiving the manifest.
        If we don't wait, we'll start overwriting the buffer with the next batch
        while the server is still reading - causing data corruption!

        Note: Caller is responsible for draining RDMA write completions
        before calling this method. This avoids redundant drain operations.
        """
        batch = BatchManifest(
            checkpoint_id=self.checkpoint_id,
            batch_index=batch_index,
            batch_size=batch_size,
            entries=entries,
            is_final=is_final,
        )

        # Always wait for ACK to ensure server finished reading before we reuse buffer
        self._run_async(self._send_and_wait_batch_ack(batch))

        logger.debug(
            f"Batch {batch_index} sent ({len(entries)} entries, {batch_size} bytes, final={is_final})"
        )

    async def _send_batch_no_wait(self, batch: BatchManifest) -> None:
        """Send batch manifest without waiting for ACK."""
        await self._send_message(MessageType.BATCH_COMPLETE, batch.serialize())

    async def _send_and_wait_batch_ack(self, batch: BatchManifest) -> None:
        """Send batch manifest and wait for ACK over TCP."""
        # Send BATCH_COMPLETE over TCP
        await self._send_message(MessageType.BATCH_COMPLETE, batch.serialize())

        # Wait for BATCH_ACK over TCP
        msg_type, payload = await self._conn.recv_control_message()
        if msg_type == MessageType.ERROR:
            raise RuntimeError(f"Server error during batch: {payload.decode()}")
        if msg_type != MessageType.BATCH_ACK:
            raise RuntimeError(f"Expected BATCH_ACK, got {msg_type}")

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Union[str, PathLike]) -> bool:
        """
        Validate if checkpoint_id is supported by RDMA storage.

        RDMA checkpoints use string identifiers (not file paths) that are
        sent to remote servers. Valid checkpoint IDs are non-empty strings.

        Args:
            checkpoint_id: String identifier or path-like object

        Returns:
            True if checkpoint_id is a valid non-empty string, False otherwise
        """
        # Reject PathLike objects (file paths not applicable for RDMA)
        if isinstance(checkpoint_id, PathLike):
            return False

        # Accept non-empty strings
        if isinstance(checkpoint_id, str) and len(checkpoint_id) > 0:
            return True

        return False
