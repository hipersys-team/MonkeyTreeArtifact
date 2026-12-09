#!/usr/bin/env python3
"""
Utilities for distributed testing with torch.distributed.

This module provides helper functions for setting up distributed training
environments and coordinating multi-rank checkpointing tests.
"""

import os
import torch
import torch.distributed as dist
from typing import Optional


def setup_distributed(backend: str = "nccl") -> tuple[int, int, int]:
    """
    Initialize distributed process group.

    Args:
        backend: Distributed backend ("nccl" for GPU, "gloo" for CPU)

    Returns:
        Tuple of (rank, local_rank, world_size)
    """
    # Get rank information from environment variables
    # These are set by torchrun or torch.distributed.launch
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # Initialize process group
    if not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            init_method="env://",
            world_size=world_size,
            rank=rank,
        )

    # Set device for this rank
    if backend == "nccl" and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    return rank, local_rank, world_size, device


def cleanup_distributed():
    """Clean up distributed process group."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_rank() -> bool:
    """Check if current process is the main rank (rank 0)."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def barrier():
    """Synchronization barrier across all ranks."""
    if dist.is_initialized():
        dist.barrier()


def broadcast_object(obj, src: int = 0):
    """
    Broadcast a Python object from src rank to all ranks.

    Args:
        obj: Object to broadcast (from src rank)
        src: Source rank

    Returns:
        The broadcasted object
    """
    if not dist.is_initialized():
        return obj

    # Create a list to hold the object
    obj_list = [obj]

    # Broadcast
    dist.broadcast_object_list(obj_list, src=src)

    return obj_list[0]


def gather_objects(obj, dst: int = 0):
    """
    Gather Python objects from all ranks to dst rank.

    Args:
        obj: Object to gather (from each rank)
        dst: Destination rank

    Returns:
        List of objects from all ranks (only valid on dst rank, None elsewhere)
    """
    if not dist.is_initialized():
        return [obj]

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # Prepare output list on destination rank
    if rank == dst:
        obj_list = [None] * world_size
    else:
        obj_list = None

    # Gather
    dist.gather_object(obj, obj_list, dst=dst)

    return obj_list


def all_gather_objects(obj):
    """
    All-gather Python objects from all ranks to all ranks.

    Args:
        obj: Object to gather (from each rank)

    Returns:
        List of objects from all ranks
    """
    if not dist.is_initialized():
        return [obj]

    world_size = dist.get_world_size()
    obj_list = [None] * world_size

    # All-gather
    dist.all_gather_object(obj_list, obj)

    return obj_list


def print_rank(msg: str, rank: Optional[int] = None):
    """
    Print message with rank prefix.

    Args:
        msg: Message to print
        rank: Rank to print from (None = all ranks)
    """
    if not dist.is_initialized():
        print(msg)
        return

    current_rank = dist.get_rank()

    if rank is None or current_rank == rank:
        print(f"[Rank {current_rank}] {msg}")


def get_distributed_sampler_state(sampler) -> dict:
    """
    Extract state from DistributedSampler.

    Args:
        sampler: torch.utils.data.DistributedSampler instance

    Returns:
        Dictionary with sampler state
    """
    if not hasattr(sampler, "epoch"):
        return {}

    return {
        "epoch": sampler.epoch,
        "num_samples": sampler.num_samples,
        "total_size": sampler.total_size,
        "rank": sampler.rank,
        "num_replicas": sampler.num_replicas,
    }


def set_distributed_sampler_state(sampler, state: dict):
    """
    Restore state to DistributedSampler.

    Args:
        sampler: torch.utils.data.DistributedSampler instance
        state: Dictionary with sampler state
    """
    if not state:
        return

    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(state.get("epoch", 0))


class DistributedTestContext:
    """
    Context manager for distributed tests.

    Handles setup and cleanup of distributed environment.

    Example:
        with DistributedTestContext() as ctx:
            rank, world_size, device = ctx.rank, ctx.world_size, ctx.device
            # Run distributed test
    """

    def __init__(self, backend: str = "nccl"):
        self.backend = backend
        self.rank = None
        self.local_rank = None
        self.world_size = None
        self.device = None

    def __enter__(self):
        self.rank, self.local_rank, self.world_size, self.device = setup_distributed(
            self.backend
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        cleanup_distributed()
        return False

    def is_main(self) -> bool:
        """Check if this is the main rank."""
        return self.rank == 0

    def barrier(self):
        """Synchronization barrier."""
        barrier()

    def print(self, msg: str, main_only: bool = False):
        """Print with rank prefix."""
        if main_only and not self.is_main():
            return
        print_rank(msg)
