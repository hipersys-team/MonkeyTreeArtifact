#!/usr/bin/env python3
"""Simple test client for RDMA checkpoint server.

Tests the complete protocol flow using TCP side channel for control messages
and RDMA Write for bulk data transfer:
1. TCP: BEGIN_CHECKPOINT -> MR_INFO
2. RDMA Write: bulk data transfer
3. TCP: BATCH_COMPLETE -> BATCH_ACK
4. TCP: END_CHECKPOINT -> ACK

Supports large transfers (>2GB) via automatic batching and chunking.
"""

import argparse
import asyncio
import time
import logging
import re
from math import ceil

from rdma_checkpoint.protocol import (
    MessageType,
    CheckpointMetadata,
    MRInfo,
    ManifestEntry,
    BatchManifest,
)
from rdma_checkpoint.pyverbs_transport import PyverbsClient, TransportConfig

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

# Test data sizes (defaults)
DEFAULT_TENSOR_SIZE = 1024 * 1024  # 1MB test tensor
TEST_CHUNK_SIZE = 256 * 1024    # 256KB chunks for RDMA Write pipelining
MANIFEST_RESERVED_SIZE = 64 * 1024  # 64KB reserved for manifest


def parse_size(size_str: str) -> int:
    """Parse human-readable size string (e.g., '1M', '2G', '500K') to bytes."""
    size_str = size_str.strip().upper()
    match = re.match(r'^(\d+(?:\.\d+)?)\s*([KMGTP]?)B?$', size_str)
    if not match:
        raise ValueError(f"Invalid size format: {size_str}. Use format like '1M', '2G', '500K'")

    value = float(match.group(1))
    unit = match.group(2)

    multipliers = {
        '': 1,
        'K': 1024,
        'M': 1024 ** 2,
        'G': 1024 ** 3,
        'T': 1024 ** 4,
        'P': 1024 ** 5,
    }

    return int(value * multipliers[unit])


async def main_async(args):
    # Parse size
    test_tensor_size = parse_size(args.size)
    logger.info(f"Test size: {test_tensor_size} bytes ({args.size})")
    logger.info(f"Connecting to {args.host}:{args.port} (RDMA) and {args.port + 1} (TCP)")

    config = TransportConfig(device_name=args.device)
    client = PyverbsClient(host=args.host, port=args.port, config=config)

    logger.info("Calling client.connect()...")
    conn = client.connect()  # Connects both TCP and RDMA
    logger.info("Connected!")

    # Step 1: Send BEGIN_CHECKPOINT over TCP
    checkpoint_id = f"test_{int(time.time())}"
    meta = CheckpointMetadata(
        checkpoint_id=checkpoint_id,
        timestamp=time.time(),
        tensor_count=1,
        total_bytes=test_tensor_size,
    )

    logger.info("Sending BEGIN_CHECKPOINT over TCP...")
    await conn.send_control_message(MessageType.BEGIN_CHECKPOINT, meta.serialize())
    logger.info("BEGIN_CHECKPOINT sent")

    # Step 2: Receive MR_INFO over TCP
    logger.info("Waiting for MR_INFO over TCP...")
    msg_type, payload = await conn.recv_control_message()
    logger.info(f"Received: type={msg_type}, length={len(payload)}")

    if msg_type != MessageType.MR_INFO:
        logger.error(f"Expected MR_INFO, got {msg_type}")
        return 1

    mr_info = MRInfo.deserialize(payload)
    conn.set_remote_mr(mr_info)
    logger.info(f"MR_INFO: addr={mr_info.addr}, rkey={mr_info.rkey}, size={mr_info.size}")

    # Calculate usable buffer size and check for batching
    usable_buffer = mr_info.size - MANIFEST_RESERVED_SIZE
    total_chunks = max(1, ceil(test_tensor_size / usable_buffer))

    if test_tensor_size > usable_buffer:
        logger.info(
            f"Test size ({test_tensor_size / (1024**3):.2f}GB) > usable buffer "
            f"({usable_buffer / (1024**3):.2f}GB). Testing batched/chunked transfer..."
        )
        logger.info(f"Will require {total_chunks} chunks across multiple batches")

    # Step 3: RDMA Write bulk data transfer with batching support
    logger.info(f"Starting RDMA Write transfer ({test_tensor_size} bytes)...")
    start_time = time.time()

    # Create reusable pattern buffer for fast data generation
    # Pre-allocate a full chunk-sized buffer to avoid slow per-write generation
    pattern = bytes(i % 256 for i in range(TEST_CHUNK_SIZE))

    # Transfer state
    batch_entries = []
    batch_size = 0
    batch_index = 0
    bytes_written = 0
    chunk_index = 0

    async def flush_batch(is_final=False):
        """Send BATCH_COMPLETE and wait for BATCH_ACK."""
        nonlocal batch_entries, batch_size, batch_index

        if not batch_entries:
            return

        batch = BatchManifest(
            checkpoint_id=checkpoint_id,
            batch_index=batch_index,
            batch_size=batch_size,
            entries=batch_entries,
            is_final=is_final,
        )

        logger.info(f"Sending BATCH_COMPLETE (batch {batch_index}, {len(batch_entries)} entries, {batch_size} bytes, final={is_final})...")
        await conn.send_control_message(MessageType.BATCH_COMPLETE, batch.serialize())

        # Wait for BATCH_ACK
        msg_type, payload = await conn.recv_control_message()
        if msg_type != MessageType.BATCH_ACK:
            if msg_type == MessageType.ERROR:
                raise RuntimeError(f"Server error: {payload.decode()}")
            raise RuntimeError(f"Expected BATCH_ACK, got {msg_type}")

        logger.info(f"BATCH_ACK received for batch {batch_index}")
        batch_index += 1
        batch_entries = []
        batch_size = 0

    # Write data in chunks, potentially spanning multiple batches
    current_offset = MANIFEST_RESERVED_SIZE
    writes_posted = 0
    writes_completed = 0
    pipeline_depth = 32

    while bytes_written < test_tensor_size:
        # Calculate available space in current batch
        current_batch_used = current_offset - MANIFEST_RESERVED_SIZE
        available = usable_buffer - current_batch_used

        # Flush if batch is full
        if available <= 0:
            # Drain pending writes
            while writes_completed < writes_posted:
                completed = conn.poll_write_completions(writes_posted - writes_completed)
                writes_completed += completed
            writes_posted = 0
            writes_completed = 0

            await flush_batch(is_final=False)
            current_offset = MANIFEST_RESERVED_SIZE
            available = usable_buffer

        # Determine chunk size for this batch
        remaining = test_tensor_size - bytes_written
        chunk_size = min(remaining, available)

        # Create manifest entry for this chunk
        entry = ManifestEntry(
            fqn="test_tensor",
            offset=current_offset,
            size=chunk_size,
            is_tensor=True,
            shape=(test_tensor_size,) if chunk_index == 0 else (),
            dtype="torch.uint8" if chunk_index == 0 else "",
            numel=test_tensor_size if chunk_index == 0 else 0,
            index=0,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            total_size=test_tensor_size,
        )
        batch_entries.append(entry)

        # Generate and write chunk data via RDMA Write with pipelining
        chunk_bytes_written = 0
        while chunk_bytes_written < chunk_size:
            # Slice from pre-allocated pattern buffer (fast)
            write_size = min(TEST_CHUNK_SIZE, chunk_size - chunk_bytes_written)
            write_data = pattern[:write_size]

            # Maintain pipeline depth
            while writes_posted - writes_completed >= pipeline_depth:
                completed = conn.poll_write_completions(1)
                writes_completed += completed

            # Post RDMA Write
            conn.post_rdma_write(write_data, current_offset + chunk_bytes_written)
            writes_posted += 1
            chunk_bytes_written += write_size

        current_offset += chunk_size
        batch_size += chunk_size
        bytes_written += chunk_size
        chunk_index += 1

        if total_chunks > 1 and chunk_index % 10 == 0:
            progress = bytes_written / test_tensor_size * 100
            logger.info(f"Progress: {progress:.1f}% ({bytes_written / (1024**3):.2f}GB / {test_tensor_size / (1024**3):.2f}GB)")

    # Drain remaining completions
    while writes_completed < writes_posted:
        completed = conn.poll_write_completions(writes_posted - writes_completed)
        writes_completed += completed

    # Flush final batch
    await flush_batch(is_final=True)

    transfer_time = time.time() - start_time
    throughput = test_tensor_size / transfer_time / (1024**3)  # GB/s
    logger.info(f"RDMA Write complete: {test_tensor_size} bytes in {transfer_time:.2f}s ({throughput:.2f} GB/s)")

    # Step 5: Send END_CHECKPOINT over TCP
    final_meta = CheckpointMetadata(
        checkpoint_id=checkpoint_id,
        timestamp=time.time(),
        tensor_count=1,
        total_bytes=test_tensor_size,
    )

    logger.info("Sending END_CHECKPOINT over TCP...")
    await conn.send_control_message(MessageType.END_CHECKPOINT, final_meta.serialize())

    # Wait for ACK
    logger.info("Waiting for ACK over TCP...")
    msg_type, payload = await conn.recv_control_message()
    logger.info(f"Received: type={msg_type}")

    if msg_type == MessageType.ACK:
        logger.info("=" * 60)
        logger.info("SUCCESS: Full checkpoint transfer complete!")
        logger.info(f"  - Control messages: TCP (port {args.port + 1})")
        logger.info(f"  - Bulk data: RDMA Write ({test_tensor_size} bytes)")
        logger.info(f"  - Batches: {batch_index}")
        logger.info(f"  - Chunks: {chunk_index}")
        logger.info(f"  - Transfer time: {transfer_time:.2f}s")
        logger.info(f"  - Throughput: {throughput:.2f} GB/s")
        logger.info("=" * 60)
    else:
        logger.error(f"Expected ACK, got {msg_type}")
        if msg_type == MessageType.ERROR:
            logger.error(f"Server error: {payload.decode()}")
        return 1

    await conn.close()
    client.close()
    logger.info("Connection closed")
    return 0


def main():
    parser = argparse.ArgumentParser(
        description='Simple checkpoint server test with RDMA Write',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Small transfer (fits in single batch)
  %(prog)s --host 192.0.2.13 --size 1M

  # Large transfer (requires multiple batches)
  %(prog)s --host 192.0.2.13 --size 5G

  # Test with 10GB (previously failed with buffer overflow)
  %(prog)s --host 192.0.2.13 --size 10G
"""
    )
    parser.add_argument('--host', required=True, help='Server hostname/IP')
    parser.add_argument('--port', type=int, default=13337, help='Server RDMA port (TCP port is RDMA port + 1)')
    parser.add_argument('--device', default=None, help='RDMA device name')
    parser.add_argument('--size', default='1M',
                        help='Test data size (e.g., 1M, 1G, 5G). Default: 1M')
    args = parser.parse_args()

    return asyncio.run(main_async(args))


if __name__ == '__main__':
    exit(main())
