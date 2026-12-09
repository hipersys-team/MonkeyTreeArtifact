#!/usr/bin/env python3
"""
Benchmark RDMA checkpoint throughput.

Usage:
    # Terminal 1: Start server
    python -m rdma_checkpoint.server --port 13337
    
    # Terminal 2: Run benchmark
    python examples/benchmark.py --remote-host localhost --size-gb 1.0
"""

import argparse
import time
import torch
import torch.distributed.checkpoint as dcp
from rdma_checkpoint import RDMACheckpointWriter, RDMACheckpointReader


def create_test_state(size_bytes: int, device: str) -> dict:
    """Create a test state dict of approximately the given size."""
    # Each float32 is 4 bytes
    numel = size_bytes // 4
    
    # Split into multiple tensors to be more realistic
    num_tensors = 10
    tensor_numel = numel // num_tensors
    
    state = {}
    for i in range(num_tensors):
        state[f"tensor_{i}"] = torch.randn(tensor_numel, device=device)
        
    actual_size = sum(t.numel() * t.element_size() for t in state.values())
    print(f"Created state dict: {num_tensors} tensors, {actual_size / 1e9:.3f} GB")
    
    return state


def benchmark_save(state: dict, remote_host: str, remote_port: int, iterations: int = 3):
    """Benchmark checkpoint save throughput."""
    total_bytes = sum(t.numel() * t.element_size() for t in state.values())
    
    times = []
    for i in range(iterations):
        writer = RDMACheckpointWriter(
            remote_host=remote_host,
            remote_port=remote_port,
            checkpoint_id=f"bench_{i}",
        )
        
        start = time.perf_counter()
        dcp.save(state, storage_writer=writer)
        elapsed = time.perf_counter() - start
        
        times.append(elapsed)
        throughput = total_bytes / elapsed / 1e9
        print(f"  Save {i+1}: {elapsed:.3f}s, {throughput:.2f} GB/s")
        
    avg_time = sum(times) / len(times)
    avg_throughput = total_bytes / avg_time / 1e9
    print(f"  Average: {avg_time:.3f}s, {avg_throughput:.2f} GB/s")
    
    return avg_throughput


def benchmark_load(state: dict, remote_host: str, remote_port: int, iterations: int = 3):
    """Benchmark checkpoint load throughput."""
    total_bytes = sum(t.numel() * t.element_size() for t in state.values())
    
    times = []
    for i in range(iterations):
        # Create fresh state dict with same structure
        load_state = {k: torch.empty_like(v) for k, v in state.items()}
        
        reader = RDMACheckpointReader(
            remote_host=remote_host,
            remote_port=remote_port,
        )
        
        start = time.perf_counter()
        dcp.load(load_state, storage_reader=reader)
        elapsed = time.perf_counter() - start
        
        times.append(elapsed)
        throughput = total_bytes / elapsed / 1e9
        print(f"  Load {i+1}: {elapsed:.3f}s, {throughput:.2f} GB/s")
        
    avg_time = sum(times) / len(times)
    avg_throughput = total_bytes / avg_time / 1e9
    print(f"  Average: {avg_time:.3f}s, {avg_throughput:.2f} GB/s")
    
    return avg_throughput


def main():
    parser = argparse.ArgumentParser(description="RDMA Checkpoint Benchmark")
    parser.add_argument("--remote-host", default="localhost", help="Checkpoint server host")
    parser.add_argument("--remote-port", type=int, default=13337, help="Checkpoint server port")
    parser.add_argument("--size-gb", type=float, default=0.1, help="Checkpoint size in GB")
    parser.add_argument("--iterations", type=int, default=3, help="Number of iterations")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-only", action="store_true", help="Only benchmark save")
    parser.add_argument("--load-only", action="store_true", help="Only benchmark load")
    
    args = parser.parse_args()
    
    size_bytes = int(args.size_gb * 1e9)
    
    print(f"RDMA Checkpoint Benchmark")
    print(f"  Server: {args.remote_host}:{args.remote_port}")
    print(f"  Device: {args.device}")
    print(f"  Target size: {args.size_gb:.2f} GB")
    print(f"  Iterations: {args.iterations}")
    print()
    
    # Create test data
    state = create_test_state(size_bytes, args.device)
    print()
    
    if not args.load_only:
        print("Benchmarking SAVE:")
        save_throughput = benchmark_save(
            state, args.remote_host, args.remote_port, args.iterations
        )
        print()
        
    if not args.save_only:
        print("Benchmarking LOAD:")
        load_throughput = benchmark_load(
            state, args.remote_host, args.remote_port, args.iterations
        )
        print()
        
    print("Summary:")
    if not args.load_only:
        print(f"  Save throughput: {save_throughput:.2f} GB/s")
    if not args.save_only:
        print(f"  Load throughput: {load_throughput:.2f} GB/s")


if __name__ == "__main__":
    main()
