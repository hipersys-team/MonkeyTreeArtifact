#!/usr/bin/env python3
"""
Standalone Llama Training with Live Migration Support

This script uses TorchTitan's Llama model but with a standalone training loop
that supports live migration via RDMA checkpoint transfer.

Unlike the full TorchTitan trainer, this is designed for simpler deployment
and easier integration with migration logic.

Usage:
    # Training workers (A, B, C, D):
    python standalone_train.py --mode train --rank 0 --world-size 4 ...

    # Replacement worker (E):
    python standalone_train.py --mode join --world-size 4 ...

    # Trigger migration:
    ./trigger_migration.sh <PID>
"""

import argparse
import asyncio
import gc
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional

# Suppress ShardedTensor deprecation warnings (migration to DTensor is future work)
warnings.filterwarnings("ignore", message=".*Please use DTensor instead.*")
warnings.filterwarnings("ignore", message=".*_get_pg_default_device.*")

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy, MixedPrecision
from torch.distributed.fsdp.wrap import ModuleWrapPolicy
from torch.utils.data import Dataset, DataLoader, DistributedSampler


@dataclass
class MigrationTimer:
    """Collect and report timing for migration phases."""

    timings: Dict[str, float] = field(default_factory=dict)
    _start_times: Dict[str, float] = field(default_factory=dict)
    role: str = "unknown"  # "sender" or "receiver"

    def start(self, phase: str, start_time: float | None = None):
        """Start timing a phase.

        Args:
            phase: Name of the phase to time
            start_time: Optional custom start time (perf_counter value).
                       If None, uses current time.
        """
        self._start_times[phase] = start_time if start_time is not None else time.perf_counter()

    def stop(self, phase: str):
        """Stop timing a phase and record duration."""
        if phase in self._start_times:
            self.timings[phase] = time.perf_counter() - self._start_times[phase]
            del self._start_times[phase]

    def record(self, phase: str, duration: float):
        """Directly record a timing."""
        self.timings[phase] = duration

    def print_summary(self):
        """Print a formatted summary of all timings."""
        print("\n" + "=" * 70)
        print(f"MIGRATION TIMING SUMMARY ({self.role.upper()})")
        print("=" * 70)

        total = 0.0
        for phase, duration in self.timings.items():
            print(f"  {phase:<40} {duration*1000:>10.2f} ms")
            total += duration

        print("-" * 70)
        print(f"  {'TOTAL':<40} {total*1000:>10.2f} ms")
        print("=" * 70 + "\n")

# Add paths for imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR))))
TORCHTITAN_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, TORCHTITAN_ROOT)

# Import TorchTitan model
from torchtitan.models.llama3 import Transformer, llama3_args

# Import RDMA checkpoint components
from src.rdma_checkpoint import CheckpointServer
from src.rdma_checkpoint.elastic_coordinator import ElasticMigrationCoordinator
from src.rdma_checkpoint.live_migration import ExternalBarrier
from src.rdma_checkpoint.fast_state_dict import FastLocalStateExtractor, fast_restore_from_saved_data, build_sharded_tensor_templates

# PyTorch DCP sharded state dict utilities
from torch.distributed import checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict, set_model_state_dict, set_optimizer_state_dict, StateDictOptions
from src.rdma_checkpoint.local_reader import LocalCheckpointReader


def configure_nccl_rings(nccl_rings: str | None):
    """Configure NCCL ring ordering if specified."""
    if nccl_rings:
        os.environ["NCCL_RINGS"] = nccl_rings
        print(f"  NCCL_RINGS set to: {nccl_rings}")


class SyntheticTokenDataset(Dataset):
    """Synthetic dataset that generates random token IDs."""

    def __init__(self, size: int = 10000, seq_len: int = 2048, vocab_size: int = 2048):
        self.size = size
        self.seq_len = seq_len
        self.vocab_size = vocab_size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        # Generate random token IDs
        input_ids = torch.randint(0, self.vocab_size, (self.seq_len,))
        # For language modeling, target is shifted input
        return input_ids, input_ids


def training_loop(
    model,
    optimizer,
    dataloader,
    device,
    rank: int,
    world_size: int,
    start_step: int = 0,
    max_steps: int = 1000,
    signal_coordinator=None,
    args=None,
    scaler=None,  # GradScaler for float16
    state_extractor: Optional[FastLocalStateExtractor] = None,
):
    """Training loop with migration support."""
    step = start_step

    # Determine if we should use autocast
    use_amp = args is not None and hasattr(args, 'torch_dtype') and args.torch_dtype != torch.float32
    amp_dtype = args.torch_dtype if use_amp else torch.float32

    # GradScaler is required for float16 to prevent gradient overflow
    # bfloat16 has the same dynamic range as float32, so it doesn't need scaling
    use_grad_scaler = amp_dtype == torch.float16
    if use_grad_scaler and scaler is None:
        scaler = torch.amp.GradScaler()

    print(f"\n[Rank {rank}] Starting training from step {step}...")
    if use_amp:
        print(f"  Using autocast with dtype={amp_dtype}")
        if use_grad_scaler:
            print(f"  Using GradScaler for float16 (prevents overflow → NaN)")

    # Debug: barrier before training to ensure all workers are ready
    if dist.is_initialized():
        print(f"  [Rank {rank}] Barrier before training loop...")
        dist.barrier()
        print(f"  [Rank {rank}] Barrier passed, starting training")

    model.train()
    data_iter = iter(dataloader)

    while step < max_steps:
        try:
            input_ids, targets = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            input_ids, targets = next(data_iter)

        input_ids = input_ids.to(device)
        targets = targets.to(device)

        # Debug: print before forward pass on first step
        if step == start_step:
            print(f"  [Rank {rank}] Step {step}: Starting forward pass...")

        optimizer.zero_grad()

        # Forward pass with optional autocast
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            output = model(input_ids)
            # Simple loss: mean of output (for demo purposes)
            # In real training, this would be cross-entropy with targets
            loss = output.mean()

        # Debug: print after forward pass on first step
        if step == start_step:
            print(f"  [Rank {rank}] Step {step}: Forward pass done, loss={loss.item():.6f}")
            print(f"  [Rank {rank}] Step {step}: Starting backward pass...")

        # Backward pass with optional gradient scaling for float16
        if use_grad_scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # Debug: print after backward pass on first step
        if step == start_step:
            print(f"  [Rank {rank}] Step {step}: Backward pass done")

        step += 1

        if step % 10 == 0:
            print(f"  [Rank {rank}] Step {step}, Loss: {loss.item():.6f}")

        # Check for migration signal
        if signal_coordinator:
            migration = check_migration(signal_coordinator, rank, world_size)
            if migration:
                print(f"\n[Rank {rank}] Migration triggered!")
                handle_migration_event(
                    args=args,
                    rank=rank,
                    world_size=world_size,
                    is_migrating=(rank == 0),
                    model=model,
                    optimizer=optimizer,
                    dataloader=dataloader,
                    step=step,
                    dest_host=migration["destination_host"],
                    dest_port=migration["destination_port"],
                    device=device,
                    state_extractor=state_extractor,
                )
                return  # Exit training loop

    print(f"\n[Rank {rank}] Training completed at step {step}")


def check_migration(signal_coordinator, rank, world_size):
    """Check if migration was triggered on any rank."""
    local_migration = signal_coordinator.check_migration_triggered()

    all_migration_info = [None] * world_size
    my_migration_info = None
    if local_migration:
        my_migration_info = {
            "destination_host": local_migration.destination_host,
            "destination_port": local_migration.destination_port,
            "triggered_by_rank": rank,
        }
    dist.all_gather_object(all_migration_info, my_migration_info)

    for info in all_migration_info:
        if info is not None:
            return info
    return None


def get_tensor_size_bytes(t) -> int:
    """Get size of tensor in bytes, handling ShardedTensor.

    ShardedTensor (from FSDP's get_state_dict) doesn't support .numel(),
    so we need to sum up the local shards instead.
    """
    try:
        from torch.distributed._shard.sharded_tensor import ShardedTensor
        if isinstance(t, ShardedTensor):
            # For ShardedTensor, sum up local shards
            return sum(
                shard.tensor.numel() * shard.tensor.element_size()
                for shard in t.local_shards()
            )
    except ImportError:
        pass
    # Regular tensor
    if isinstance(t, torch.Tensor):
        return t.numel() * t.element_size()
    return 0


def handle_migration_event(
    args,
    rank: int,
    world_size: int,
    is_migrating: bool,
    model,
    optimizer,
    dataloader,
    step: int,
    dest_host: str,
    dest_port: int,
    device,
    state_extractor: Optional[FastLocalStateExtractor] = None,
):
    """Handle migration event using sharded state dict (no all-gather).

    With sharded approach:
    - Each rank keeps only its own shard (1/N of the model)
    - Only the migrating rank (A) sends its shard via RDMA to E
    - Non-migrating ranks (B, C, D) keep their shards in memory
    - No all-gather communication needed - 4x memory and transfer savings

    Args:
        state_extractor: Optional FastLocalStateExtractor for optimized extraction.
            If provided, uses fast extraction (~300ms) instead of get_state_dict (~4s).
    """
    from torch.distributed import checkpoint as dcp
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    import numpy as np
    import random

    timer = MigrationTimer(role="sender" if is_migrating else f"staying_rank{rank}")

    # Sync before checkpoint
    print(f"  [Rank {rank}] Syncing before checkpoint...")
    timer.start("barrier_sync")
    dist.barrier()
    timer.stop("barrier_sync")

    # ALL ranks call get_state_dict() together (collective operation)
    # This ensures proper DCP serialization format for RDMA transfer
    print(f"  [Rank {rank}] Getting state dict for checkpoint...")
    timer.start("get_state_dict")
    model_state, optim_state = get_state_dict(model, optimizer)
    timer.stop("get_state_dict")

    # For staying ranks, ALSO extract raw tensors for fast restore
    if state_extractor is not None and not is_migrating:
        print(f"  [Rank {rank}] Extracting raw tensors for fast restore...")
        timer.start("extract_state_dicts")
        raw_model_state, raw_optim_state = state_extractor.extract_state_dicts(model, optimizer)
        timer.stop("extract_state_dicts")
        use_fast_restore = True
    else:
        raw_model_state, raw_optim_state = None, None
        use_fast_restore = False

    # Create checkpoint dict with sharded state
    timer.start("create_checkpoint")
    checkpoint = {
        "model": model_state,
        "optim": optim_state,
        "training_state": {
            "step": step,
            "epoch": 0,
            "batch_idx": 0,
        },
        "dataloader": {
            "sampler_epoch": (
                dataloader.sampler.epoch
                if hasattr(dataloader.sampler, "epoch")
                else None
            ),
        },
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    timer.stop("create_checkpoint")

    # Calculate checkpoint size from model parameters directly
    checkpoint_size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"  [Rank {rank}] Sharded checkpoint size: {checkpoint_size_bytes / 1024 / 1024:.2f} MB")

    # ALL workers call dcp.save() together BEFORE destroying process group
    # Each worker uses a different storage writer based on role
    from src.rdma_checkpoint.live_migration import InMemoryStorageWriter

    saved_checkpoint_data = None  # Will be set by non-migrating workers (DCP format)
    saved_raw_model_state = None  # Will be set for fast restore path
    saved_raw_optim_state = None  # Will be set for fast restore path

    if is_migrating:
        # Migrating worker: send to destination via RDMA
        print(f"  [Rank {rank}] Saving checkpoint via RDMA to {dest_host}:{dest_port}...")
        from src.rdma_checkpoint.writer import RDMACheckpointWriter

        timer.start("rdma_connection_setup")
        writer = RDMACheckpointWriter(remote_host=dest_host, remote_port=dest_port)
        timer.stop("rdma_connection_setup")

        timer.start("dcp_save")
        dcp.save(checkpoint, storage_writer=writer, no_dist=True)
        timer.stop("dcp_save")

        transfer_time = timer.timings.get("dcp_save", 0)
        if transfer_time > 0:
            speed_gbps = (checkpoint_size_bytes * 8) / (transfer_time * 1e9)
            print(f"  [Rank {rank}] Transfer speed: {speed_gbps:.2f} Gbps")
        print(f"  [Rank {rank}] Checkpoint sent via RDMA!")
    else:
        # Non-migrating workers: save state for later restore
        if use_fast_restore:
            # Fast path: keep raw tensors for direct restore (skip DCP serialization)
            print(f"  [Rank {rank}] Keeping raw state tensors for fast restore...")
            timer.start("save_raw_state")
            # Clone tensors to ensure they're independent of the model buffers
            # Use raw_model_state/raw_optim_state from fast extraction (not model_state from get_state_dict)
            saved_raw_model_state = {k: v.clone() for k, v in raw_model_state.items()}
            saved_raw_optim_state = raw_optim_state  # Already cloned in extract_state_dicts
            timer.stop("save_raw_state")
            print(f"  [Rank {rank}] Raw state saved ({len(saved_raw_model_state)} model params)")
        else:
            # Legacy path: use DCP serialization
            print(f"  [Rank {rank}] Saving checkpoint to memory via DCP...")
            timer.start("dcp_save")
            memory_writer = InMemoryStorageWriter()
            dcp.save(checkpoint, storage_writer=memory_writer, no_dist=True)
            saved_checkpoint_data = memory_writer.get_checkpoint()
            # DEBUG: Print what's in saved checkpoint data
            print(f"[DEBUG SAVE Rank {rank}] checkpoint_data keys after get_checkpoint(): {list(saved_checkpoint_data.keys())[:10]}...")
            print(f"[DEBUG SAVE Rank {rank}] __metadata__ exists: {'__metadata__' in saved_checkpoint_data}")
            if '__metadata__' in saved_checkpoint_data:
                meta = saved_checkpoint_data['__metadata__']
                all_keys = list(meta.state_dict_metadata.keys())
                step_keys = [k for k in all_keys if 'step' in k]
                print(f"[DEBUG SAVE Rank {rank}] metadata has {len(all_keys)} keys")
                print(f"[DEBUG SAVE Rank {rank}] step keys: {step_keys[:5]}...")
            timer.stop("dcp_save")
            print(f"  [Rank {rank}] Checkpoint saved to memory")

    # Now destroy process group (after dcp.save completes)
    print(f"  [Rank {rank}] Destroying process group...")
    timer.start("destroy_process_group")
    dist.destroy_process_group()
    timer.stop("destroy_process_group")

    if is_migrating:
        # Signal completion and exit
        timer.start("barrier_checkpoint_complete")
        barrier = ExternalBarrier(
            host=args.rendezvous_host,
            port=args.rendezvous_port,
            world_size=world_size,
            rank=rank,
            is_master=True,
        )
        barrier.barrier("checkpoint_complete")
        timer.stop("barrier_checkpoint_complete")

        timer.print_summary()
        print(f"  [Rank {rank}] Exiting...")
        sys.exit(0)
    else:
        # Non-migrating ranks: keep original rank (shard ID matches rank)
        # Zero data movement approach: each worker keeps its shard, rank = shard ID
        print(f"  [Rank {rank}] Keeping sharded state in memory (no transfer needed)")
        saved_training_step = checkpoint["training_state"]["step"]  # Save step before checkpoint is consumed
        new_rank = rank  # Keep same rank - shard ID matches rank

        # Clean up original checkpoint data (no longer needed, saved_checkpoint_data has serialized copy)
        del checkpoint
        del model_state
        del optim_state
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [Rank {rank}] Freed original checkpoint state dicts")

        # Clean up old model and optimizer to free GPU memory BEFORE barrier
        # (Free ~12GB to make room for new model creation)
        del model
        del optimizer
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [Rank {rank}] Freed old model/optimizer memory")

        # Pipeline Optimization: Start base model creation in background thread
        # while waiting for checkpoint_complete barrier. This overlaps ~120ms of
        # model creation with the ~4s barrier wait time.
        import concurrent.futures
        from torchtitan.models.llama3.model.model import TransformerBlock

        model_args = llama3_args[args.model_flavor]
        model_args.max_seq_len = args.seq_len

        def create_base_model():
            """Create base model in background (no CUDA sync needed)."""
            with torch.device(device):
                base_model = Transformer(model_args)
            return base_model.to(args.torch_dtype)

        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        model_future = executor.submit(create_base_model)
        print(f"  [Rank {rank}] Started base model creation in background thread")

        # Wait for all to complete checkpoint (overlaps with model creation)
        timer.start("barrier_checkpoint_complete")
        barrier = ExternalBarrier(
            host=args.rendezvous_host,
            port=args.rendezvous_port,
            world_size=world_size,
            rank=rank,
            is_master=False,
        )
        barrier.barrier("checkpoint_complete")
        timer.stop("barrier_checkpoint_complete")
        print(f"  [Rank {rank}] All workers completed checkpoint")

        # Wait for replacement worker (E becomes rank 0, staying workers keep ranks 1,2,3)
        print(f"  [Rank {rank}] Keeping rank {new_rank}, waiting for replacement...")

        timer.start("wait_for_replacement")
        barrier2 = ExternalBarrier(
            host=dest_host,
            port=args.rendezvous_port,
            world_size=world_size,
            rank=new_rank,
            is_master=False,
        )
        barrier2.barrier("new_worker_ready", timeout=120.0)
        timer.stop("wait_for_replacement")
        print(f"  [Rank {new_rank}] Replacement worker ready!")

        # Configure NCCL ring ordering if specified
        configure_nccl_rings(args.nccl_rings)

        # Reform process group with SAME rank (shard ID matches rank)
        # Restrict NCCL to RDMA network interface to avoid discovering stale Worker A on wan0
        os.environ.setdefault("NCCL_SOCKET_IFNAME", "^wan0,lo,docker")  # override via env to match your NICs
        print(f"  [Rank {new_rank}] Initializing new process group...")
        print(f"  [Rank {new_rank}] dest_host={dest_host}")
        timer.start("init_process_group")
        init_method = f"tcp://{dest_host}:{args.new_master_port}"
        print(f"  [Rank {new_rank}] init_method={init_method}")
        dist.init_process_group(
            backend="nccl",
            init_method=init_method,
            world_size=world_size,
            rank=new_rank,
        )
        timer.stop("init_process_group")

        # Get base model from background thread (likely already complete)
        print(f"  [Rank {new_rank}] Waiting for base model creation to complete...")
        timer.start("recreate_model")
        base_model = model_future.result()
        executor.shutdown(wait=False)
        timer.stop("recreate_model")

        # Wrap with FSDP FIRST (before loading shards)
        timer.start("fsdp_init")
        mp_policy = MixedPrecision(
            param_dtype=args.torch_dtype,
            reduce_dtype=torch.float32,
            buffer_dtype=args.torch_dtype,
        )
        new_model = FSDP(
            base_model,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mp_policy,
            auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
            device_id=torch.cuda.current_device(),
            use_orig_params=True,
        )
        timer.stop("fsdp_init")

        # Create new optimizer
        new_optimizer = torch.optim.AdamW(new_model.parameters(), lr=args.lr, fused=True)

        # NOTE: Worker E now uses build_sharded_tensor_templates() (non-collective)
        # so staying workers no longer need to call get_state_dict() for coordination.
        # This saves ~4.4s of wasted collective time!

        # Restore state to model and optimizer
        if use_fast_restore and saved_raw_model_state is not None:
            # Fast path: Create new extractor and use direct restore
            print(f"  [Rank {new_rank}] Creating new state extractor for fast restore...")
            timer.start("create_extractor")
            new_extractor = FastLocalStateExtractor(new_model, new_optimizer)
            timer.stop("create_extractor")

            print(f"  [Rank {new_rank}] Fast restoring model and optimizer state...")
            timer.start("fast_restore")
            fast_restore_from_saved_data(
                new_model,
                new_optimizer,
                saved_raw_model_state,
                saved_raw_optim_state,
                new_extractor,
            )
            timer.stop("fast_restore")
            print(f"  [Rank {new_rank}] Fast restore complete")

            # Clean up saved raw state
            del saved_raw_model_state
            del saved_raw_optim_state
            del new_extractor
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [Rank {new_rank}] Freed saved raw state data")
        else:
            # Legacy path: use DCP load + set_state_dict
            from src.rdma_checkpoint.in_memory_reader import InMemoryCheckpointReader

            print(f"  [Rank {new_rank}] Getting state dict templates...")
            timer.start("get_state_dict")
            model_state_dict, optim_state_dict = get_state_dict(new_model, new_optimizer)
            timer.stop("get_state_dict")

            # Create checkpoint structure for DCP
            checkpoint = {
                "model": model_state_dict,
                "optim": optim_state_dict,
            }

            # Create reader with state_dict to get correct full tensor sizes
            print(f"  [Rank {new_rank}] Creating reader...")
            timer.start("create_reader")
            reader = InMemoryCheckpointReader.from_dcp_save(saved_checkpoint_data, state_dict=checkpoint)
            timer.stop("create_reader")

            print(f"  [Rank {new_rank}] Calling dcp.load() from memory...")
            timer.start("dcp_load")
            dcp.load(checkpoint, storage_reader=reader)
            timer.stop("dcp_load")
            print(f"  [Rank {new_rank}] Checkpoint loaded from memory")

            # Clean up saved checkpoint data (no longer needed after dcp.load)
            del saved_checkpoint_data
            del reader
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [Rank {new_rank}] Freed saved checkpoint data (~12GB)")

            # Apply loaded state to model and optimizer
            print(f"  [Rank {new_rank}] Applying state dict to model and optimizer...")
            timer.start("set_state_dict")
            set_state_dict(
                model=new_model,
                optimizers=new_optimizer,
                model_state_dict=checkpoint["model"],
                optim_state_dict=checkpoint["optim"],
                options=StateDictOptions(strict=False),
            )
            timer.stop("set_state_dict")
            print(f"  [Rank {new_rank}] State dict applied")

            # Clean up checkpoint dict
            del checkpoint
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  [Rank {new_rank}] Freed loaded checkpoint data")

        timer.print_summary()
        print(f"  [Rank {new_rank}] Continuing training...")

        # Continue training
        training_loop(
            model=new_model,
            optimizer=new_optimizer,
            dataloader=dataloader,
            device=device,
            rank=new_rank,
            world_size=world_size,
            start_step=saved_training_step,
            max_steps=args.max_steps,
            signal_coordinator=None,  # No more migration after reform
            args=args,
        )


def train_mode(args):
    """Training mode for workers A, B, C, D."""
    rank = args.rank
    world_size = args.world_size

    # Initialize process group
    init_method = f"tcp://{args.master_addr}:{args.master_port}"
    print(f"Initializing process group: {init_method}, rank={rank}, world_size={world_size}")

    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=world_size,
        rank=rank,
    )

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    print(f"\n=== Rank {rank}/{world_size} Training Mode (Llama) ===")
    print(f"  PID: {os.getpid()}")
    print(f"  Device: {device}")
    print(f"  Model: {args.model_flavor}")
    print(f"  Dtype: {args.dtype}")

    # Create model
    model_args = llama3_args[args.model_flavor]
    # Override max_seq_len to match our actual sequence length (saves memory on position embeddings)
    model_args.max_seq_len = args.seq_len
    print(f"  Model config: dim={model_args.dim}, layers={model_args.n_layers}, heads={model_args.n_heads}")
    print(f"  Sequence length: {args.seq_len}, Batch size: {args.batch_size}")

    # Create model with specified dtype
    with torch.device(device):
        model = Transformer(model_args)
    model = model.to(args.torch_dtype)
    model.init_weights()

    # Calculate and print model size (before sharding)
    model_size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"  Model size (before sharding): {model_size_bytes / 1024 / 1024 / 1024:.2f} GB")

    # Wrap with FSDP
    from torchtitan.models.llama3.model.model import TransformerBlock

    # Set up mixed precision policy
    mp_policy = MixedPrecision(
        param_dtype=args.torch_dtype,
        reduce_dtype=torch.float32,  # Use fp32 for gradient reduction for stability
        buffer_dtype=args.torch_dtype,
    )

    # Wrap each TransformerBlock separately for better memory efficiency
    fsdp_model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
        device_id=torch.cuda.current_device(),
        use_orig_params=True,  # Better compatibility with optimizer
    )
    print(f"  FSDP initialized with FULL_SHARD strategy")

    # Create optimizer (after FSDP wrapping)
    # Use fused=True so optimizer states (exp_avg, exp_avg_sq) match param dtype (bf16)
    optimizer = torch.optim.AdamW(fsdp_model.parameters(), lr=args.lr, fused=True)

    # Create fast state extractor for optimized migration
    # This caches FSDP metadata to enable ~300ms extraction vs ~4s for get_state_dict
    print(f"  Creating FastLocalStateExtractor for optimized migration...")
    state_extractor = FastLocalStateExtractor(fsdp_model, optimizer)
    print(f"  FastLocalStateExtractor initialized")

    # Create dataloader
    dataset = SyntheticTokenDataset(
        size=10000,
        seq_len=args.seq_len,
        vocab_size=model_args.vocab_size
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)

    # Setup migration signal handler
    signal_coordinator = ElasticMigrationCoordinator(rank=rank, world_size=world_size)
    signal_coordinator.install_signal_handler()
    print(f"  Migration signal handler installed")
    print(f"  To trigger: ./scripts/trigger_migration.sh {os.getpid()}")

    # Training loop
    training_loop(
        model=fsdp_model,
        optimizer=optimizer,
        dataloader=dataloader,
        device=device,
        rank=rank,
        world_size=world_size,
        start_step=0,
        max_steps=args.max_steps,
        signal_coordinator=signal_coordinator,
        args=args,
        state_extractor=state_extractor,
    )

    if dist.is_initialized():
        dist.destroy_process_group()


async def join_mode(args):
    """Join mode for replacement worker E.

    ZERO DATA MOVEMENT APPROACH: E receives shard 0 from A via RDMA, then joins
    as rank 0 (matching its shard ID). No all-gather needed - each worker's
    shard ID matches its rank.

    Order of operations:
    1. Start checkpoint server and wait for RDMA transfer (receives shard 0 only)
    2. Signal ready and join process group as rank 0 (E is new master)
    3. Create model and wrap with FSDP
    4. Load checkpoint via DCP with LocalCheckpointReader (handles ShardedTensor properly)
    5. Continue training
    """
    import io
    import numpy as np
    import random

    timer = MigrationTimer(role="receiver")

    print(f"\n=== Replacement Worker Join Mode (Llama) ===")
    print(f"  Checkpoint port: {args.checkpoint_port}")
    print(f"  Model: {args.model_flavor}")
    print(f"  Dtype: {args.dtype}")
    # Initialize device first
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    new_rank = 0  # E takes rank 0 (has shard 0 from leaving Worker A)
    print(f"  Will join as rank {new_rank} (has shard 0, becomes new master)")

    # Start checkpoint server
    print(f"\n[1/5] Starting checkpoint server...")
    timer.start("server_startup")
    server = CheckpointServer(port=args.checkpoint_port)
    server_task = asyncio.create_task(server.start())
    await asyncio.sleep(0.5)
    timer.stop("server_startup")
    print(f"  Waiting for sharded checkpoint (shard 0 only)...")

    # Wait for checkpoint (this is the RDMA receive time)
    timer.start("wait_for_rdma_transfer")
    while len(server._checkpoints) == 0:
        await asyncio.sleep(0.1)
    timer.stop("wait_for_rdma_transfer")

    checkpoint_id = list(server._checkpoints.keys())[0]
    checkpoint = server._checkpoints[checkpoint_id]

    # Start total_load_time from when transfer actually began (not idle wait time)
    # This uses the perf_counter timestamp stored when the sender connected
    timer.start("total_load_time", start_time=checkpoint.transfer_start_time)

    print(f"  Received sharded checkpoint: {checkpoint_id}")

    # Checkpoint received - will load via DCP (don't extract tensors manually)
    print(f"\n[2/5] Checkpoint received, will load via DCP...")
    # DCP will handle tensor extraction and ShardedTensor creation properly

    # Signal ready and initialize process group
    # E is now rank 0 (master) because it has shard 0
    print(f"\n[3/5] Signaling ready and initializing distributed...")

    timer.start("barrier_new_worker_ready")
    barrier = ExternalBarrier(
        host=args.rendezvous_host,
        port=args.rendezvous_port,
        world_size=args.world_size,
        rank=new_rank,
        is_master=True,  # E is master (rank 0)
    )
    barrier.barrier("new_worker_ready", timeout=120.0)
    timer.stop("barrier_new_worker_ready")
    print(f"  All workers ready")

    # Configure NCCL ring ordering if specified
    configure_nccl_rings(args.nccl_rings)

    # Initialize process group with clean CUDA state
    # E is rank 0 (has shard 0, is new master)
    # Restrict NCCL to RDMA network interface to avoid discovering stale Worker A on wan0
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "^wan0,lo,docker")  # override via env to match your NICs
    print(f"  [Worker E] Creating TCP store as master (rank {new_rank})")
    print(f"  [Worker E] args.rendezvous_host={args.rendezvous_host}")
    timer.start("init_process_group")
    init_method = f"tcp://{args.rendezvous_host}:{args.new_master_port}"
    print(f"  [Worker E] init_method={init_method}")
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=args.world_size,
        rank=new_rank,  # rank 0
    )
    timer.stop("init_process_group")
    print(f"  Process group initialized (rank {new_rank}, new master)")

    # Create model, wrap with FSDP, then load checkpoint via DCP
    print(f"\n[4/5] Creating model and loading checkpoint via DCP...")
    from torchtitan.models.llama3.model.model import TransformerBlock

    model_args = llama3_args[args.model_flavor]
    model_args.max_seq_len = args.seq_len
    stored_ckpt = server.get_checkpoint(checkpoint_id)

    timer.start("create_model")
    print(f"  Sequence length: {args.seq_len}, Batch size: {args.batch_size}")
    with torch.device(device):
        model = Transformer(model_args)
    model = model.to(args.torch_dtype)
    timer.stop("create_model")

    timer.start("fsdp_init")
    mp_policy = MixedPrecision(
        param_dtype=args.torch_dtype,
        reduce_dtype=torch.float32,
        buffer_dtype=args.torch_dtype,
    )
    fsdp_model = FSDP(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=mp_policy,
        auto_wrap_policy=ModuleWrapPolicy({TransformerBlock}),
        device_id=torch.cuda.current_device(),
        use_orig_params=True,
    )
    timer.stop("fsdp_init")
    print(f"  FSDP initialized with FULL_SHARD strategy")

    # Create optimizer
    timer.start("create_optimizer")
    optimizer = torch.optim.AdamW(fsdp_model.parameters(), lr=args.lr, fused=True)
    timer.stop("create_optimizer")

    # Load checkpoint via DCP (properly handles ShardedTensor)
    print(f"  Loading checkpoint via DCP...")
    timer.start("load_state_dict")

    # Build ShardedTensor templates WITHOUT collective operations
    # This avoids the expensive get_state_dict() collective (~4.4s) since
    # staying workers now skip the get_state_dict_sync call entirely
    print(f"  [Worker E] Building ShardedTensor templates (non-collective)...")
    sys.stdout.flush()
    model_state_dict, optim_state_dict = build_sharded_tensor_templates(fsdp_model, optimizer)
    print(f"  [Worker E] Templates built (no collective ops)")
    sys.stdout.flush()

    # Create the full checkpoint structure that DCP expects
    checkpoint = {
        "model": model_state_dict,
        "optim": optim_state_dict,
    }

    # Use LocalCheckpointReader to load from server's in-memory checkpoint
    # DEBUG: Check if dcp.load modifies model params in-place
    sample_param = list(fsdp_model.parameters())[0]
    print(f"  [DEBUG Worker E] Before dcp.load: param[0] sum={sample_param.sum().item():.6f}")

    print(f"  [Worker E] BEFORE dcp.load()...")
    sys.stdout.flush()
    # DEBUG: Print template keys before dcp.load to verify FQN format
    print(f"  [DEBUG] Template model keys: {list(checkpoint['model'].keys())[:5]}")
    print(f"  [DEBUG] Template optim keys: {list(checkpoint['optim']['state'].keys())[:5]}")
    sys.stdout.flush()
    # Pass checkpoint so reader can fix metadata sizes from ShardedTensors
    reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id, state_dict=checkpoint)
    dcp.load(checkpoint, storage_reader=reader, no_dist=True)
    print(f"  [Worker E] AFTER dcp.load()")
    sys.stdout.flush()

    # DEBUG: Check if model params changed after dcp.load
    print(f"  [DEBUG Worker E] After dcp.load: param[0] sum={sample_param.sum().item():.6f}")

    # Apply loaded state to model and optimizer
    # NOTE: We use direct load_state_dict() instead of set_state_dict() because
    # set_state_dict() has internal collective operations that expect all ranks
    # to participate. However, staying workers use fast_restore_from_saved_data()
    # which bypasses set_state_dict() entirely, causing a collective deadlock.
    # After dcp.load(), checkpoint["model"] and checkpoint["optim"] already
    # contain the correct tensor data, so we just need to copy them directly.
    print(f"  [Worker E] Applying state dict (non-collective)...")
    sys.stdout.flush()

    # Debug: show checkpoint structure
    print(f"  [DEBUG Worker E] checkpoint['model'] keys (first 5): {list(checkpoint['model'].keys())[:5]}")
    print(f"  [DEBUG Worker E] checkpoint['model'] first value type: {type(list(checkpoint['model'].values())[0])}")

    # Extract raw tensors from DCP's ShardedTensors and copy directly to FSDP buffers
    # (Avoids collective operations in load_state_dict)
    from src.rdma_checkpoint.fast_state_dict import apply_checkpoint_to_fsdp
    apply_checkpoint_to_fsdp(fsdp_model, optimizer, checkpoint["model"], checkpoint["optim"])
    print(f"  [Worker E] Model and optimizer state applied (direct copy)")
    sys.stdout.flush()
    timer.stop("load_state_dict")
    print(f"  [Worker E] Model and optimizer loaded successfully via DCP")

    # DEBUG: Check final param value
    print(f"  [DEBUG Worker E] After load_state_dict: param[0] sum={sample_param.sum().item():.6f}")

    # Load training state and RNG from stored checkpoint bytes_data
    # (stored_ckpt was already retrieved earlier for vocab_size inference)
    timer.start("load_metadata")

    # Debug: print available keys in checkpoint
    print(f"  [DEBUG] bytes_data keys: {list(stored_ckpt.bytes_data.keys())}")
    print(f"  [DEBUG] tensor keys (first 5): {list(stored_ckpt.tensors.keys())[:5]}")

    training_state = {"step": 0, "epoch": 0, "batch_idx": 0}
    rng_state = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }

    # DCP flattens nested dicts, so training_state.step instead of training_state
    if "training_state.step" in stored_ckpt.bytes_data:
        step_bytes = stored_ckpt.bytes_data["training_state.step"].data
        training_state["step"] = torch.load(io.BytesIO(step_bytes), weights_only=False)
    if "training_state.epoch" in stored_ckpt.bytes_data:
        epoch_bytes = stored_ckpt.bytes_data["training_state.epoch"].data
        training_state["epoch"] = torch.load(io.BytesIO(epoch_bytes), weights_only=False)
    if "training_state.batch_idx" in stored_ckpt.bytes_data:
        batch_bytes = stored_ckpt.bytes_data["training_state.batch_idx"].data
        training_state["batch_idx"] = torch.load(io.BytesIO(batch_bytes), weights_only=False)
    # Legacy format: training_state as single key (fallback)
    elif "training_state" in stored_ckpt.bytes_data:
        training_bytes = stored_ckpt.bytes_data["training_state"].data
        training_state = torch.load(io.BytesIO(training_bytes), weights_only=False)

    if "rng_state.torch" in stored_ckpt.tensors:
        numpy_data = stored_ckpt.tensors["rng_state.torch"].data
        rng_state["torch"] = torch.from_numpy(numpy_data.copy())
    if "rng_state.cuda.0" in stored_ckpt.tensors:
        numpy_data = stored_ckpt.tensors["rng_state.cuda.0"].data
        rng_state["cuda"] = [torch.from_numpy(numpy_data.copy())]
    if "rng_state.numpy" in stored_ckpt.bytes_data:
        rng_bytes = stored_ckpt.bytes_data["rng_state.numpy"].data
        rng_state["numpy"] = torch.load(io.BytesIO(rng_bytes), weights_only=False)
    if "rng_state.python" in stored_ckpt.bytes_data:
        rng_bytes = stored_ckpt.bytes_data["rng_state.python"].data
        rng_state["python"] = torch.load(io.BytesIO(rng_bytes), weights_only=False)
    timer.stop("load_metadata")
    print(f"  Checkpoint loaded: step={training_state.get('step', 0)}")

    # Restore RNG state
    timer.start("restore_rng_state")
    torch.set_rng_state(rng_state["torch"])
    if rng_state["cuda"] is not None:
        torch.cuda.set_rng_state_all(rng_state["cuda"])
    np.random.set_state(rng_state["numpy"])
    random.setstate(rng_state["python"])
    timer.stop("restore_rng_state")

    # Stop server
    await server.stop()
    server_task.cancel()
    try:
        await server_task
    except asyncio.CancelledError:
        pass

    # Create dataloader
    timer.start("create_dataloader")
    dataset = SyntheticTokenDataset(
        size=10000,
        seq_len=args.seq_len,
        vocab_size=model_args.vocab_size
    )
    sampler = DistributedSampler(dataset, num_replicas=args.world_size, rank=new_rank, shuffle=True)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, sampler=sampler)
    timer.stop("create_dataloader")

    timer.stop("total_load_time")
    timer.print_summary()

    # Continue training
    print(f"\n[5/5] Continuing training...")
    training_loop(
        model=fsdp_model,
        optimizer=optimizer,
        dataloader=dataloader,
        device=device,
        rank=new_rank,
        world_size=args.world_size,
        start_step=training_state.get("step", 0),
        max_steps=args.max_steps,
        signal_coordinator=None,
        args=args,
    )

    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Llama Training with Live Migration")
    parser.add_argument("--mode", choices=["train", "join"], required=True)
    parser.add_argument("--model-flavor", type=str, default="debugmodel",
                        choices=["debugmodel", "8B", "70B", "405B"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--dtype", type=str, default="float32",
                        choices=["float32", "bfloat16", "float16"],
                        help="Data type for model (bfloat16 recommended for 8B+)")

    # Distributed args
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--master-addr", type=str, default=None,
                        help="Rank 0 address for the initial process group (required for --mode train)")
    parser.add_argument("--master-port", type=int, default=29500)

    # Migration args
    parser.add_argument("--checkpoint-port", type=int, default=13337)
    parser.add_argument("--rendezvous-host", type=str, required=True)
    parser.add_argument("--rendezvous-port", type=int, default=29501)
    parser.add_argument("--new-master-port", type=int, default=29502)
    parser.add_argument("--nccl-rings", type=str, default=None,
                        help="NCCL ring order after migration, e.g. '1,2,3,0'")

    args = parser.parse_args()
    if args.mode == "train" and not args.master_addr:
        parser.error("--master-addr is required for --mode train")

    # Convert dtype string to torch dtype
    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    args.torch_dtype = dtype_map[args.dtype]

    if args.mode == "train":
        train_mode(args)
    else:
        asyncio.run(join_mode(args))


if __name__ == "__main__":
    main()
