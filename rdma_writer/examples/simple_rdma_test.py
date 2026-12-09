#!/usr/bin/env python3
"""High-performance RDMA bulk transfer test using RDMA Write.

This test uses one-sided RDMA Write operations for near line-rate throughput.
The server registers memory and shares addr/rkey with the client via TCP.
The client writes directly to server memory without server CPU involvement.

Usage:
    # Terminal 1 (server with 2GB buffer):
    python examples/simple_rdma_test.py server --port 18515 --buffer 2G

    # Terminal 2 (client transfers 1GB):
    python examples/simple_rdma_test.py client --host <server-ip> --size 1G --chunk 1M

Environment variables:
    RDMA_DEVICE - RDMA device name (e.g., mlx5_0)
    RDMA_GID_INDEX - GID index for RoCEv2 (default: 0)
"""

import argparse
import asyncio
import socket
import struct
import time
import sys

from pyverbs.mr import MR
from pyverbs.enums import IBV_ACCESS_LOCAL_WRITE, IBV_ACCESS_REMOTE_WRITE, IBV_SEND_SIGNALED

from rdma_checkpoint.pyverbs_transport import (
    PyverbsServer, PyverbsClient, TransportConfig
)

# Header format: total_size (8 bytes) + chunk_size (4 bytes) + num_chunks (4 bytes)
HEADER_FORMAT = "!QII"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

# MR info format: addr (8 bytes) + rkey (4 bytes) + size (4 bytes)
MR_INFO_FORMAT = "!QII"
MR_INFO_SIZE = struct.calcsize(MR_INFO_FORMAT)

# Default pipeline depth (concurrent RDMA Writes in flight)
DEFAULT_PIPELINE_DEPTH = 32


def parse_size(size_str: str) -> int:
    """Parse size string like '100M' or '1G' to bytes."""
    size_str = size_str.strip().upper()
    multipliers = {'K': 1024, 'M': 1024**2, 'G': 1024**3}

    if size_str[-1] in multipliers:
        return int(float(size_str[:-1]) * multipliers[size_str[-1]])
    return int(size_str)


def format_size(size_bytes: int | float) -> str:
    """Format bytes to human-readable string."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} TB"


def format_rate(bytes_per_sec: float) -> str:
    """Format transfer rate to human-readable string."""
    gbps = (bytes_per_sec * 8) / 1e9
    return f"{gbps:.2f} Gbps ({format_size(bytes_per_sec)}/s)"


def tcp_send_all(sock: socket.socket, data: bytes) -> None:
    """Send all data over TCP socket."""
    sent = 0
    while sent < len(data):
        n = sock.send(data[sent:])
        if n == 0:
            raise ConnectionError("TCP connection closed")
        sent += n


def tcp_recv_exact(sock: socket.socket, size: int) -> bytes:
    """Receive exact number of bytes from TCP socket."""
    data = b""
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("TCP connection closed")
        data += chunk
    return data


async def run_server_async(host: str, port: int, device: str | None, buffer_size: int):
    """Server: register large buffer, share MR info via TCP, wait for RDMA Writes."""
    config = TransportConfig(device_name=device)
    server = PyverbsServer(host, port, config=config)
    server.start_listening()
    print(f"Server listening on {host}:{port} (RDMA) and {port + 1} (TCP)")

    loop = asyncio.get_event_loop()

    # Accept both TCP and RDMA connections
    conn = await server.accept_async()
    tcp_sock = conn._tcp_socket
    print("Connection accepted (TCP + RDMA)")

    # Register large buffer for remote write access
    recv_mr = MR(
        conn.cmid.pd,
        length=buffer_size,
        access=IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE,
    )
    print(f"Registered {format_size(buffer_size)} buffer for RDMA Write")
    print(f"  addr: {recv_mr.buf:#x}, rkey: {recv_mr.rkey:#x}")

    # Send MR info to client over TCP
    mr_info = struct.pack(MR_INFO_FORMAT, recv_mr.buf, recv_mr.rkey, buffer_size)
    await loop.sock_sendall(tcp_sock, mr_info)
    print("MR info sent to client via TCP")

    # Wait for client READY over TCP
    ready_data = await loop.sock_recv(tcp_sock, 16)
    print(f"Client ready: {ready_data}")

    # Receive transfer info from client over TCP
    header_data = tcp_recv_exact(tcp_sock, HEADER_SIZE)
    total_size, chunk_size, num_chunks = struct.unpack(HEADER_FORMAT, header_data)
    print(f"Transfer: {format_size(total_size)} in {num_chunks} chunks of {format_size(chunk_size)}")

    # Wait for client to finish RDMA Writes (DONE message over TCP)
    print("Waiting for RDMA Write transfer...")
    start_time = time.perf_counter()

    done_data = tcp_recv_exact(tcp_sock, 4)
    elapsed = time.perf_counter() - start_time

    print(f"\nTransfer complete!")
    print(f"  Total: {format_size(total_size)}")
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Rate: {format_rate(total_size / elapsed)}")

    # Optionally verify data (first few bytes)
    data_sample = recv_mr.read(min(16, total_size), 0)
    print(f"  First bytes: {list(data_sample[:16])}")

    await conn.close()
    server.stop()
    print("Server stopped")
    sys.stdout.flush()


def run_server(host: str, port: int, device: str | None, buffer_size: int):
    """Server wrapper that runs the async server."""
    asyncio.run(run_server_async(host, port, device, buffer_size))


def run_client(host: str, port: int, device: str | None,
               total_size: int, chunk_size: int, pipeline_depth: int):
    """Client: connect, get MR info via TCP, perform RDMA Writes with pipelining."""
    config = TransportConfig(device_name=device)
    client = PyverbsClient(host, port, config=config)

    print(f"Connecting to {host}:{port} (RDMA) and {port + 1} (TCP)...")
    conn = client.connect()  # Connects both TCP and RDMA
    tcp_sock = conn._tcp_socket
    tcp_sock.setblocking(True)  # Use blocking mode for simplicity
    print("Connected")

    # Receive server's MR info over TCP
    mr_info_data = tcp_recv_exact(tcp_sock, MR_INFO_SIZE)
    remote_addr, remote_rkey, remote_size = struct.unpack(MR_INFO_FORMAT, mr_info_data)
    print(f"Server MR: addr={remote_addr:#x}, rkey={remote_rkey:#x}, size={format_size(remote_size)}")

    # Send READY to server over TCP
    tcp_send_all(tcp_sock, b"READY")

    # Validate transfer size
    if total_size > remote_size:
        raise ValueError(f"Transfer size {format_size(total_size)} exceeds server buffer {format_size(remote_size)}")

    # Calculate transfer parameters
    num_chunks = (total_size + chunk_size - 1) // chunk_size
    print(f"Transfer: {format_size(total_size)} in {num_chunks} chunks of {format_size(chunk_size)}")
    print(f"Pipeline depth: {pipeline_depth}")

    # Send transfer info to server over TCP
    header = struct.pack(HEADER_FORMAT, total_size, chunk_size, num_chunks)
    tcp_send_all(tcp_sock, header)

    # Register local send buffer
    send_mr = MR(conn.cmid.pd, length=chunk_size, access=IBV_ACCESS_LOCAL_WRITE)

    # Fill with test pattern (pre-computed for speed)
    pattern = bytes(range(256))
    test_data = (pattern * ((chunk_size // 256) + 1))[:chunk_size]
    send_mr.write(test_data, chunk_size)

    # Perform RDMA Writes with pipelining
    print("Starting RDMA Write transfer...")
    start_time = time.perf_counter()

    writes_posted = 0
    writes_completed = 0
    offset = 0

    while writes_completed < num_chunks:
        # Post writes up to pipeline depth
        while writes_posted - writes_completed < pipeline_depth and writes_posted < num_chunks:
            write_size = min(chunk_size, total_size - offset)
            conn.cmid.post_write(
                mr=send_mr,
                length=write_size,
                remote_addr=remote_addr + offset,
                rkey=remote_rkey,
                flags=IBV_SEND_SIGNALED,
            )
            writes_posted += 1
            offset += write_size

        # Poll for completions - keep polling while pipeline is full
        in_flight = writes_posted - writes_completed
        while in_flight > 0:
            wc = conn.cmid.get_send_comp()
            if wc is None:
                # Break only if there's room to post more writes
                if in_flight < pipeline_depth:
                    break
                # Pipeline full - must wait for at least one completion
                continue
            if wc.status != 0:
                raise RuntimeError(f"RDMA Write failed with status {wc.status}")
            writes_completed += 1
            in_flight = writes_posted - writes_completed

            # Progress update every 100 chunks or on last chunk
            if writes_completed % 100 == 0 or writes_completed == num_chunks:
                elapsed = time.perf_counter() - start_time
                completed_bytes = min(writes_completed * chunk_size, total_size)
                rate = completed_bytes / elapsed if elapsed > 0 else 0
                print(f"  {writes_completed}/{num_chunks} chunks ({format_rate(rate)})")

    elapsed = time.perf_counter() - start_time

    # Send DONE message to server over TCP
    tcp_send_all(tcp_sock, b"DONE")

    print(f"\nTransfer complete!")
    print(f"  Total: {format_size(total_size)}")
    print(f"  Time: {elapsed:.3f}s")
    print(f"  Rate: {format_rate(total_size / elapsed)}")

    client.close()
    print("Success!")
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(
        description="High-performance RDMA bulk transfer using RDMA Write",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        "mode",
        choices=["server", "client"],
        help="Run as server or client"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind (server) or connect to (client)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=18515,
        help="RDMA port number (TCP port is RDMA port + 1)"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="RDMA device name (e.g., mlx5_0), overrides RDMA_DEVICE env var"
    )
    parser.add_argument(
        "--size",
        default="10M",
        help="Total transfer size (e.g., 10M, 1G) - client only"
    )
    parser.add_argument(
        "--chunk",
        default="1M",
        help="Chunk size for each RDMA Write (e.g., 64K, 1M) - client only"
    )
    parser.add_argument(
        "--buffer",
        default="2G",
        help="Server receive buffer size (e.g., 2G, 4G) - server only"
    )
    parser.add_argument(
        "--pipeline",
        type=int,
        default=DEFAULT_PIPELINE_DEPTH,
        help=f"Number of concurrent RDMA Writes (default: {DEFAULT_PIPELINE_DEPTH})"
    )
    args = parser.parse_args()

    try:
        if args.mode == "server":
            buffer_size = parse_size(args.buffer)
            run_server(args.host, args.port, args.device, buffer_size)
        else:
            total_size = parse_size(args.size)
            chunk_size = parse_size(args.chunk)
            run_client(args.host, args.port, args.device, total_size, chunk_size, args.pipeline)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
