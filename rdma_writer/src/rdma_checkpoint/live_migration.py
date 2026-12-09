"""
Live FSDP Migration Utilities

This module provides utilities for migrating FSDP-wrapped models between servers
while keeping non-migrating workers running (avoiding full elastic restart).

Key components:
- FSDPStateManager: Unwrap/rewrap FSDP models to preserve state during process group transitions
- ExternalBarrier: TCPStore-based coordination for workers during migration
- LiveMigrationCoordinator: Orchestrates the migration handoff between old and new workers

Usage:
    # On migrating worker (A):
    coordinator = LiveMigrationCoordinator(rank=0, world_size=2, is_migrating=True)
    coordinator.save_and_migrate(fsdp_model, optimizer, dest_host, dest_port)

    # On non-migrating worker (B):
    coordinator = LiveMigrationCoordinator(rank=1, world_size=2, is_migrating=False)
    new_model, new_optimizer = coordinator.wait_and_reform(fsdp_model, optimizer)

    # On new worker (C):
    coordinator = LiveMigrationCoordinator(rank=0, world_size=2, is_joining=True)
    model, optimizer = coordinator.join_and_load(checkpoint_server, model_class)
"""

import logging
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import TCPStore
from torch.distributed.checkpoint import StorageWriter
from torch.distributed.checkpoint.planner import SavePlan, SavePlanner
from torch.distributed.checkpoint.metadata import Metadata
from torch.distributed.checkpoint.storage import WriteResult
from torch.futures import Future
import io

logger = logging.getLogger(__name__)


class InMemoryStorageWriter(StorageWriter):
    """
    A DCP StorageWriter that saves checkpoint to memory.

    Used by non-migrating workers to participate in DCP's distributed
    coordination while just keeping the checkpoint in RAM.
    """

    def __init__(self):
        self.checkpoint_data = {}
        self._bytes_written = 0

    def reset(self, checkpoint_id=None):
        self.checkpoint_data = {}
        self._bytes_written = 0
        return self

    def set_up_storage_writer(self, is_coordinator: bool) -> None:
        pass

    def prepare_local_plan(self, plan: SavePlan) -> SavePlan:
        return plan

    def prepare_global_plan(self, plans: list) -> list:
        return plans

    def write_data(self, plan: SavePlan, planner: SavePlanner) -> Future:
        fut = Future()
        results = []

        for write_item in plan.items:
            data = planner.resolve_data(write_item)
            fqn = str(write_item.index.fqn)

            if isinstance(data, torch.Tensor):
                # Store tensor directly
                self.checkpoint_data[fqn] = data.clone()
                size = data.numel() * data.element_size()
            else:
                # Store bytes
                if isinstance(data, io.BytesIO):
                    data = data.getvalue()
                self.checkpoint_data[fqn] = data
                size = len(data)

            self._bytes_written += size
            results.append(WriteResult(
                index=write_item.index,
                size_in_bytes=size,
                storage_data=fqn,
            ))

        fut.set_result(results)
        return fut

    def finish(self, metadata: Metadata, results) -> None:
        # DEBUG: Print what's in metadata being saved
        import torch.distributed as dist
        rank = dist.get_rank() if dist.is_initialized() else -1
        print(f"[DEBUG SAVE Rank {rank}] finish() called")
        if metadata:
            all_keys = list(metadata.state_dict_metadata.keys())
            step_keys = [k for k in all_keys if 'step' in k]
            print(f"[DEBUG SAVE Rank {rank}] metadata has {len(all_keys)} keys")
            print(f"[DEBUG SAVE Rank {rank}] step keys in metadata: {step_keys[:5]}...")
        else:
            print(f"[DEBUG SAVE Rank {rank}] metadata is None!")

        self.checkpoint_data["__metadata__"] = metadata
        logger.info(f"InMemoryStorageWriter: saved {self._bytes_written / 1e6:.1f} MB to memory")

    def get_checkpoint(self):
        """Return the saved checkpoint data."""
        return self.checkpoint_data

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id) -> bool:
        """Validate checkpoint ID - always valid for in-memory storage."""
        return True


@dataclass
class MigrationContext:
    """Context information for migration coordination."""
    world_size: int
    old_rank: int
    new_rank: int
    rendezvous_host: str
    rendezvous_port: int
    migration_id: str


class FSDPStateManager:
    """
    Manages FSDP state during process group transitions.

    The challenge: FSDP wrappers hold references to the process group, which
    becomes invalid after destroy_process_group(). This class handles:
    - Unwrapping FSDP to preserve parameters in GPU memory
    - Rewrapping with a new FSDP instance after process group reinit
    """

    @staticmethod
    def unwrap_fsdp(fsdp_model: FSDP) -> Dict[str, torch.Tensor]:
        """
        Extract parameters from FSDP wrapper while keeping them in GPU memory.

        Uses FSDP.summon_full_params() to temporarily materialize the full
        parameters on this rank, then clones them for preservation.

        Args:
            fsdp_model: FSDP-wrapped model

        Returns:
            Dictionary mapping parameter names to tensors (on GPU)
        """
        logger.info("Unwrapping FSDP model to preserve parameters...")

        with FSDP.summon_full_params(fsdp_model, writeback=False):
            # Temporarily materialize full params on this rank
            params = {}
            for name, param in fsdp_model.named_parameters():
                # Clone to keep in GPU memory after context exits
                params[name] = param.detach().clone()

        logger.info(f"  Preserved {len(params)} parameters in GPU memory")
        return params

    @staticmethod
    def rewrap_fsdp(
        params: Dict[str, torch.Tensor],
        model_factory,
        device: torch.device,
        **fsdp_kwargs
    ) -> FSDP:
        """
        Create new FSDP wrapper from preserved parameters.

        Args:
            params: Dictionary of parameter name -> tensor
            model_factory: Callable that returns a model instance (e.g., lambda: SimpleModel(hidden_size=1024))
            device: Device to place model on
            **fsdp_kwargs: Additional kwargs for FSDP wrapper

        Returns:
            New FSDP-wrapped model with restored parameters
        """
        logger.info("Rewrapping model with FSDP...")

        # Create fresh model instance from factory
        if not callable(model_factory):
            raise TypeError(f"model_factory must be callable, got {type(model_factory)}")

        model = model_factory().to(device)

        # Load preserved parameters
        model.load_state_dict(params)

        # Wrap with FSDP using new process group
        fsdp_model = FSDP(model, **fsdp_kwargs)

        logger.info("  ✓ Model rewrapped with FSDP")
        return fsdp_model


class DDPStateManager:
    """
    Manages DDP state during process group transitions.

    Unlike FSDP, DDP doesn't shard parameters - each rank has the complete model.
    This makes unwrap/rewrap much simpler than FSDP.
    """

    @staticmethod
    def unwrap_ddp(ddp_model: DDP) -> Dict[str, torch.Tensor]:
        """
        Extract parameters from DDP wrapper.

        DDP wraps the model in .module - parameters are already complete,
        no need for summon_full_params like FSDP.

        Args:
            ddp_model: DDP-wrapped model

        Returns:
            Dictionary mapping parameter names to tensors (on GPU)
        """
        logger.info("Unwrapping DDP model to preserve parameters...")

        # DDP stores the actual model in .module
        params = {}
        for name, param in ddp_model.module.named_parameters():
            # Clone to keep in GPU memory
            params[name] = param.detach().clone()

        logger.info(f"  Preserved {len(params)} parameters in GPU memory")
        return params

    @staticmethod
    def rewrap_ddp(
        params: Dict[str, torch.Tensor],
        model_factory,
        device: torch.device,
        **ddp_kwargs
    ) -> DDP:
        """
        Create new DDP wrapper from preserved parameters.

        Args:
            params: Dictionary of parameter name -> tensor
            model_factory: Callable that returns a model instance
            device: Device to place model on
            **ddp_kwargs: Additional kwargs for DDP wrapper

        Returns:
            New DDP-wrapped model with restored parameters
        """
        logger.info("Rewrapping model with DDP...")

        # Create fresh model instance from factory
        if not callable(model_factory):
            raise TypeError(f"model_factory must be callable, got {type(model_factory)}")

        model = model_factory().to(device)

        # Load preserved parameters
        model.load_state_dict(params)

        # Wrap with DDP using new process group
        ddp_model = DDP(model, **ddp_kwargs)

        logger.info("  ✓ Model rewrapped with DDP")
        return ddp_model


class ExternalBarrier:
    """
    TCPStore-based coordination for migration handoff.

    Since we destroy the torch.distributed process group during migration,
    we can't use dist.barrier(). This provides external coordination via TCPStore.
    """

    def __init__(self, host: str, port: int, world_size: int, rank: int, is_master: bool = False):
        """
        Initialize external barrier.

        Args:
            host: TCPStore host
            port: TCPStore port (different from NCCL rendezvous)
            world_size: Number of workers in the barrier
            rank: This worker's rank
            is_master: Whether this worker is the master (initializes store)
        """
        self.host = host
        self.port = port
        self.world_size = world_size
        self.rank = rank
        self.is_master = is_master

        # Create TCPStore for coordination
        self.store = TCPStore(
            host_name=host,
            port=port,
            world_size=world_size,
            is_master=is_master,
            timeout=timedelta(seconds=60),  # 60 second timeout
        )

        logger.info(f"ExternalBarrier initialized: host={host}, port={port}, rank={rank}")

    def signal_ready(self, key: str):
        """Signal that this worker is ready at a checkpoint."""
        full_key = f"{key}_rank{self.rank}"
        self.store.set(full_key, "1")
        logger.info(f"  Signaled ready: {full_key}")

    def wait_for_all(self, key: str, timeout: float = 60.0):
        """Wait for all workers to signal ready.

        Uses exponential backoff polling: starts at 1ms, doubles each iteration
        up to 100ms max. This reduces latency when workers are nearly synchronized
        while avoiding excessive CPU usage during longer waits.
        """
        logger.info(f"  Waiting for all workers at '{key}'...")

        start_time = time.time()
        for rank in range(self.world_size):
            if rank == self.rank:
                continue  # Don't wait for ourselves

            full_key = f"{key}_rank{rank}"

            # Exponential backoff: 1ms initial, 100ms max
            poll_interval = 0.001  # 1ms
            max_interval = 0.1     # 100ms

            while True:
                try:
                    value = self.store.get(full_key)
                    if value == b"1":
                        break
                except Exception:
                    pass

                if time.time() - start_time > timeout:
                    raise TimeoutError(f"Timeout waiting for rank {rank} at barrier '{key}'")

                time.sleep(poll_interval)
                poll_interval = min(poll_interval * 2, max_interval)

        logger.info(f"  ✓ All workers ready at '{key}'")

    def barrier(self, key: str, timeout: float = 60.0):
        """Full barrier: signal ready and wait for all others."""
        self.signal_ready(key)
        self.wait_for_all(key, timeout)


class LiveMigrationCoordinator:
    """
    Orchestrates live FSDP migration between workers.

    Handles three roles:
    1. Migrating worker (A): Saves checkpoint and exits
    2. Non-migrating worker (B): Preserves state, waits for new worker, reforms group
    3. New worker (C): Loads checkpoint, joins group
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        rendezvous_host: str = "localhost",
        rendezvous_port: int = 29501,
        migration_id: Optional[str] = None,
    ):
        """
        Initialize migration coordinator.

        Args:
            rank: Current rank
            world_size: Current world size
            rendezvous_host: TCPStore host for coordination
            rendezvous_port: TCPStore port (NOT the NCCL rendezvous port)
            migration_id: Unique identifier for this migration
        """
        self.rank = rank
        self.world_size = world_size
        self.rendezvous_host = rendezvous_host
        self.rendezvous_port = rendezvous_port
        self.migration_id = migration_id or f"migration_{int(time.time())}"

        logger.info(f"LiveMigrationCoordinator initialized: rank={rank}, world_size={world_size}")

    def save_and_migrate(
        self,
        fsdp_model: FSDP,
        optimizer: torch.optim.Optimizer,
        dest_host: str,
        dest_port: int,
        training_state: Optional[Dict[str, Any]] = None,
    ):
        """
        Migrating worker (A): Save checkpoint via RDMA and exit.

        Args:
            fsdp_model: FSDP-wrapped model
            optimizer: Optimizer
            dest_host: Destination checkpoint server host
            dest_port: Destination checkpoint server port
            training_state: Additional training state (step, epoch, etc.)
        """
        from torch.distributed.fsdp import StateDictType
        from torch.distributed import checkpoint as dcp
        from .writer import RDMACheckpointWriter

        logger.info(f"[Rank {self.rank}] Starting migration to {dest_host}:{dest_port}")

        # Use SHARDED_STATE_DICT to save only this rank's shard
        with FSDP.state_dict_type(fsdp_model, StateDictType.SHARDED_STATE_DICT):
            state_dict = {
                "model": fsdp_model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }

            if training_state:
                state_dict["training_state"] = training_state

        # Send via RDMA
        writer = RDMACheckpointWriter(remote_host=dest_host, remote_port=dest_port)
        dcp.save(state_dict, storage_writer=writer)

        logger.info(f"[Rank {self.rank}] ✓ Checkpoint sent to {dest_host}:{dest_port}")
        logger.info(f"[Rank {self.rank}] Destroying process group and exiting...")

        # Clean up
        dist.destroy_process_group()

    def save_and_migrate_ddp(
        self,
        ddp_model: DDP,
        optimizer: torch.optim.Optimizer,
        dest_host: str,
        dest_port: int,
        training_state: Optional[Dict[str, Any]] = None,
    ):
        """
        Migrating worker (A): Save DDP checkpoint via RDMA and exit.

        Unlike FSDP, DDP sends the full model (no sharding).

        Args:
            ddp_model: DDP-wrapped model
            optimizer: Optimizer
            dest_host: Destination checkpoint server host
            dest_port: Destination checkpoint server port
            training_state: Additional training state (step, epoch, etc.)
        """
        from torch.distributed import checkpoint as dcp
        from .writer import RDMACheckpointWriter

        logger.info(f"[Rank {self.rank}] Starting DDP migration to {dest_host}:{dest_port}")

        # DDP: Use standard state_dict (no SHARDED_STATE_DICT)
        # Each rank has the full model, so just save it directly
        state_dict = {
            "model": ddp_model.module.state_dict(),
            "optimizer": optimizer.state_dict(),
        }

        if training_state:
            state_dict["training_state"] = training_state

        # Send via RDMA
        writer = RDMACheckpointWriter(remote_host=dest_host, remote_port=dest_port)
        dcp.save(state_dict, storage_writer=writer)

        logger.info(f"[Rank {self.rank}] ✓ DDP checkpoint sent to {dest_host}:{dest_port}")
        logger.info(f"[Rank {self.rank}] Destroying process group and exiting...")

        # Clean up
        dist.destroy_process_group()

    def wait_and_reform(
        self,
        fsdp_model: FSDP,
        optimizer: torch.optim.Optimizer,
        model_factory,
        device: torch.device,
        new_world_size: int,
        new_rank: int,
        init_method: Optional[str] = None,
    ) -> tuple[FSDP, torch.optim.Optimizer]:
        """
        Non-migrating worker (B): Wait for new worker and reform process group.

        Args:
            fsdp_model: Current FSDP-wrapped model
            optimizer: Current optimizer
            model_factory: Callable that returns a model instance
            device: Device to place model on
            new_world_size: New world size after migration
            new_rank: This worker's new rank
            init_method: NCCL init method (e.g., "tcp://host:port")

        Returns:
            Tuple of (new_fsdp_model, new_optimizer)
        """
        logger.info(f"[Rank {self.rank}] Preparing to wait for new worker...")

        # 1. Unwrap FSDP to preserve parameters
        params = FSDPStateManager.unwrap_fsdp(fsdp_model)

        # 2. Destroy process group
        logger.info(f"[Rank {self.rank}] Destroying old process group...")
        dist.destroy_process_group()

        # 3. Wait for new worker via external barrier
        logger.info(f"[Rank {self.rank}] Waiting for new worker to signal ready...")
        barrier = ExternalBarrier(
            host=self.rendezvous_host,
            port=self.rendezvous_port,
            world_size=new_world_size,
            rank=new_rank,
            is_master=False,
        )
        barrier.wait_for_all("new_worker_ready", timeout=120.0)

        # 4. Reinitialize process group
        logger.info(f"[Rank {self.rank}] Reinitializing process group (world_size={new_world_size}, rank={new_rank})...")

        if init_method:
            logger.info(f"  Using init_method: {init_method}")
            dist.init_process_group(
                backend="nccl",
                init_method=init_method,
                world_size=new_world_size,
                rank=new_rank,
            )
        else:
            # Fallback to environment variables (requires MASTER_ADDR, MASTER_PORT, etc.)
            logger.info("  Using environment variables for init")
            dist.init_process_group(backend="nccl", world_size=new_world_size, rank=new_rank)

        # 5. Rewrap with FSDP
        new_fsdp_model = FSDPStateManager.rewrap_fsdp(params, model_factory, device)

        # 6. Recreate optimizer
        new_optimizer = type(optimizer)(new_fsdp_model.parameters(), **optimizer.defaults)
        # TODO: Restore optimizer state if needed

        logger.info(f"[Rank {new_rank}] ✓ Process group reformed, training can resume")
        return new_fsdp_model, new_optimizer

    def wait_and_reform_ddp(
        self,
        ddp_model: DDP,
        optimizer: torch.optim.Optimizer,
        model_factory,
        device: torch.device,
        new_world_size: int,
        new_rank: int,
        init_method: Optional[str] = None,
    ) -> tuple[DDP, torch.optim.Optimizer]:
        """
        Non-migrating worker (B): Wait for new worker and reform DDP process group.

        Args:
            ddp_model: Current DDP-wrapped model
            optimizer: Current optimizer
            model_factory: Callable that returns a model instance
            device: Device to place model on
            new_world_size: New world size after migration
            new_rank: This worker's new rank
            init_method: NCCL init method (e.g., "tcp://host:port")

        Returns:
            Tuple of (new_ddp_model, new_optimizer)
        """
        logger.info(f"[Rank {self.rank}] Preparing to wait for new worker (DDP)...")

        # 1. Unwrap DDP to preserve parameters (simpler than FSDP)
        params = DDPStateManager.unwrap_ddp(ddp_model)

        # 2. Destroy process group
        logger.info(f"[Rank {self.rank}] Destroying old process group...")
        dist.destroy_process_group()

        # 3. Wait for new worker via external barrier
        logger.info(f"[Rank {self.rank}] Waiting for new worker to signal ready...")
        barrier = ExternalBarrier(
            host=self.rendezvous_host,
            port=self.rendezvous_port,
            world_size=new_world_size,
            rank=new_rank,
            is_master=False,
        )
        barrier.wait_for_all("new_worker_ready", timeout=120.0)

        # 4. Reinitialize process group
        logger.info(f"[Rank {self.rank}] Reinitializing process group (world_size={new_world_size}, rank={new_rank})...")

        if init_method:
            logger.info(f"  Using init_method: {init_method}")
            dist.init_process_group(
                backend="nccl",
                init_method=init_method,
                world_size=new_world_size,
                rank=new_rank,
            )
        else:
            # Fallback to environment variables
            logger.info("  Using environment variables for init")
            dist.init_process_group(backend="nccl", world_size=new_world_size, rank=new_rank)

        # 5. Rewrap with DDP
        new_ddp_model = DDPStateManager.rewrap_ddp(params, model_factory, device)

        # 6. Recreate optimizer
        new_optimizer = type(optimizer)(new_ddp_model.parameters(), **optimizer.defaults)

        logger.info(f"[Rank {new_rank}] ✓ Process group reformed, training can resume")
        return new_ddp_model, new_optimizer

    def join_and_load(
        self,
        checkpoint_server,
        model_factory,
        checkpoint_id: str,
        device: torch.device,
        new_world_size: int,
        new_rank: int,
        init_method: Optional[str] = None,
    ) -> tuple[FSDP, torch.optim.Optimizer, Dict[str, Any]]:
        """
        New worker (C): Load checkpoint and join process group.

        Args:
            checkpoint_server: CheckpointServer instance with received checkpoint
            model_factory: Callable that returns a model instance
            checkpoint_id: ID of checkpoint to load
            device: Device to place model on
            new_world_size: New world size
            new_rank: This worker's new rank
            init_method: NCCL init method (e.g., "tcp://host:port")

        Returns:
            Tuple of (fsdp_model, optimizer, training_state)
        """
        from torch.distributed.fsdp import StateDictType
        from torch.distributed import checkpoint as dcp
        from .local_reader import LocalCheckpointReader

        logger.info(f"[New Worker] Loading checkpoint {checkpoint_id}...")

        # 1. Load checkpoint from local server
        reader = LocalCheckpointReader(checkpoint_server, checkpoint_id=checkpoint_id)

        # 2. Initialize model
        model = model_factory().to(device)
        optimizer = torch.optim.Adam(model.parameters())  # Will be overwritten

        # 3. Load with SHARDED_STATE_DICT
        with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
            state_dict = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "training_state": {},
            }
            dcp.load(state_dict, storage_reader=reader)
            model.load_state_dict(state_dict["model"])
            optimizer.load_state_dict(state_dict["optimizer"])

        training_state = state_dict.get("training_state", {})

        # 4. Signal ready to waiting workers
        logger.info(f"[New Worker] Signaling ready to other workers...")
        barrier = ExternalBarrier(
            host=self.rendezvous_host,
            port=self.rendezvous_port,
            world_size=new_world_size,
            rank=new_rank,
            is_master=True,
        )
        barrier.signal_ready("new_worker_ready")

        # 5. Initialize process group
        logger.info(f"[New Worker] Initializing process group (world_size={new_world_size}, rank={new_rank})...")

        if init_method:
            logger.info(f"  Using init_method: {init_method}")
            dist.init_process_group(
                backend="nccl",
                init_method=init_method,
                world_size=new_world_size,
                rank=new_rank,
            )
        else:
            # Fallback to environment variables (requires MASTER_ADDR, MASTER_PORT, etc.)
            logger.info("  Using environment variables for init")
            dist.init_process_group(backend="nccl", world_size=new_world_size, rank=new_rank)

        # 6. Wrap with FSDP
        fsdp_model = FSDP(model)

        logger.info(f"[New Worker] ✓ Joined process group and loaded checkpoint")
        return fsdp_model, optimizer, training_state

    def join_and_load_ddp(
        self,
        checkpoint_server,
        model_factory,
        checkpoint_id: str,
        device: torch.device,
        new_world_size: int,
        new_rank: int,
        init_method: Optional[str] = None,
    ) -> tuple[DDP, torch.optim.Optimizer, Dict[str, Any]]:
        """
        New worker (C): Load DDP checkpoint and join process group.

        Args:
            checkpoint_server: CheckpointServer instance with received checkpoint
            model_factory: Callable that returns a model instance
            checkpoint_id: ID of checkpoint to load
            device: Device to place model on
            new_world_size: New world size
            new_rank: This worker's new rank
            init_method: NCCL init method (e.g., "tcp://host:port")

        Returns:
            Tuple of (ddp_model, optimizer, training_state)
        """
        from torch.distributed import checkpoint as dcp
        from .local_reader import LocalCheckpointReader

        logger.info(f"[New Worker] Loading DDP checkpoint {checkpoint_id}...")

        # 1. Load checkpoint from local server
        reader = LocalCheckpointReader(checkpoint_server, checkpoint_id=checkpoint_id)

        # 2. Initialize model
        model = model_factory().to(device)
        optimizer = torch.optim.Adam(model.parameters())  # Will be overwritten

        # 3. Load with standard state_dict (no SHARDED_STATE_DICT for DDP)
        state_dict = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "training_state": {},
        }
        dcp.load(state_dict, storage_reader=reader)
        model.load_state_dict(state_dict["model"])
        optimizer.load_state_dict(state_dict["optimizer"])

        training_state = state_dict.get("training_state", {})

        # 4. Signal ready to waiting workers
        logger.info(f"[New Worker] Signaling ready to other workers...")
        barrier = ExternalBarrier(
            host=self.rendezvous_host,
            port=self.rendezvous_port,
            world_size=new_world_size,
            rank=new_rank,
            is_master=True,
        )
        barrier.signal_ready("new_worker_ready")

        # 5. Initialize process group
        logger.info(f"[New Worker] Initializing process group (world_size={new_world_size}, rank={new_rank})...")

        if init_method:
            logger.info(f"  Using init_method: {init_method}")
            dist.init_process_group(
                backend="nccl",
                init_method=init_method,
                world_size=new_world_size,
                rank=new_rank,
            )
        else:
            # Fallback to environment variables
            logger.info("  Using environment variables for init")
            dist.init_process_group(backend="nccl", world_size=new_world_size, rank=new_rank)

        # 6. Wrap with DDP
        ddp_model = DDP(model)

        logger.info(f"[New Worker] ✓ Joined process group and loaded DDP checkpoint")
        return ddp_model, optimizer, training_state


# ============================================================================
# Simplified Migration Approach
# ============================================================================


class SimpleMigrationCoordinator:
    """
    Simplified migration using full checkpoints.

    Instead of preserving state in GPU memory during process group transitions,
    we checkpoint everything and reload. This properly preserves:
    - Model parameters
    - Optimizer state (momentum, Adam states, etc.)
    - Dataloader state (batch position, sampler state)
    - RNG state (torch, cuda, numpy, python)

    Usage:
        # On both A and B when migration is triggered:
        coordinator = SimpleMigrationCoordinator(rank, world_size, ...)

        # Create full checkpoint
        checkpoint = create_full_checkpoint(model, optimizer, dataloader, step, epoch, batch_idx)

        # A sends to C, B saves to memory
        coordinator.checkpoint_and_migrate(checkpoint, dest_host, dest_port, is_migrating=(rank==0))

        # Both wait and destroy
        coordinator.barrier_and_destroy()

        # A exits, B continues
        if is_migrating:
            sys.exit(0)
        else:
            checkpoint = coordinator.reload_from_memory()
            # ... re-init process group ...
            restore_from_checkpoint(checkpoint, model, optimizer, dataloader)
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        rendezvous_host: str = "localhost",
        rendezvous_port: int = 29501,
    ):
        """
        Initialize simplified migration coordinator.

        Args:
            rank: Current rank
            world_size: Current world size
            rendezvous_host: TCPStore host for coordination
            rendezvous_port: TCPStore port (NOT the NCCL rendezvous port)
        """
        self.rank = rank
        self.world_size = world_size
        self.rendezvous_host = rendezvous_host
        self.rendezvous_port = rendezvous_port
        self._saved_checkpoint = None  # For B's in-memory checkpoint

        logger.info(
            f"SimpleMigrationCoordinator initialized: rank={rank}, world_size={world_size}"
        )

    def checkpoint_and_migrate(
        self,
        state_dict: Dict[str, Any],
        dest_host: str,
        dest_port: int,
        is_migrating: bool,
    ):
        """
        Create checkpoint - called by ALL workers when migration triggered.

        IMPORTANT: This method first destroys the process group, then saves
        independently. This is necessary because DCP coordinates between ranks
        and deduplicates writes - but A and B save to DIFFERENT destinations
        (A to RDMA, B to memory), so we need each rank to save ALL tensors.

        Args:
            state_dict: Full checkpoint including model, optimizer, dataloader, rng
            dest_host: C's checkpoint server host (only used if is_migrating)
            dest_port: C's checkpoint server port (only used if is_migrating)
            is_migrating: True for A (sends to C), False for B (saves to memory)
        """
        from torch.distributed import checkpoint as dcp

        # Step 1: Sync all workers before checkpoint
        logger.info(f"[Rank {self.rank}] Syncing before checkpoint...")
        dist.barrier()

        # Step 2: Destroy process group so each rank can save independently
        # This prevents DCP from coordinating/deduplicating across ranks
        logger.info(f"[Rank {self.rank}] Destroying process group for independent saves...")
        dist.destroy_process_group()

        # Step 3: Each rank saves ALL tensors to its own destination
        if is_migrating:
            # A: Send ALL tensors to C via RDMA
            logger.info(f"[Rank {self.rank}] Sending checkpoint to {dest_host}:{dest_port} via RDMA...")
            from .writer import RDMACheckpointWriter

            writer = RDMACheckpointWriter(remote_host=dest_host, remote_port=dest_port)
            dcp.save(state_dict, storage_writer=writer)
            logger.info(f"[Rank {self.rank}] ✓ Checkpoint sent to {dest_host}:{dest_port}")
        else:
            # B: Keep state_dict in memory (no DCP needed, just store it)
            logger.info(f"[Rank {self.rank}] Saving checkpoint to local memory...")
            self._saved_checkpoint = state_dict
            logger.info(f"[Rank {self.rank}] ✓ Checkpoint saved to memory")

    def barrier_and_destroy(self):
        """Wait for all checkpoints to complete using external barrier.

        Note: Process group is already destroyed in checkpoint_and_migrate(),
        so we only use external barrier here.
        """
        logger.info(f"[Rank {self.rank}] Waiting for all workers to complete checkpointing...")

        barrier = ExternalBarrier(
            host=self.rendezvous_host,
            port=self.rendezvous_port,
            world_size=self.world_size,
            rank=self.rank,
            is_master=(self.rank == 0),
        )
        barrier.barrier("checkpoint_complete")

        logger.info(f"[Rank {self.rank}] ✓ All checkpoints complete")

    def reload_from_memory(self) -> Dict[str, Any]:
        """
        For B: Reload from in-memory checkpoint.

        Returns:
            Checkpoint state dict
        """
        if self._saved_checkpoint is None:
            raise RuntimeError("No checkpoint saved in memory")

        logger.info(f"[Rank {self.rank}] Reloading checkpoint from memory...")
        return self._saved_checkpoint


def create_full_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader,
    step: int,
    epoch: int,
    batch_idx: int,
) -> Dict[str, Any]:
    """
    Create checkpoint with ALL state needed to resume training exactly.

    This captures everything needed for exact reproducibility:
    - Model parameters
    - Optimizer state (momentum buffers, Adam exp_avg/exp_avg_sq, etc.)
    - Training progress (step, epoch, batch position)
    - Dataloader state (sampler epoch for shuffling)
    - RNG state (torch, cuda, numpy, python)

    Args:
        model: Model to checkpoint (can be FSDP, DDP, or unwrapped)
        optimizer: Optimizer to checkpoint
        dataloader: Dataloader to checkpoint
        step: Current training step
        epoch: Current epoch
        batch_idx: Current batch index within epoch

    Returns:
        Complete checkpoint state dict
    """
    import numpy as np
    import random

    logger.info("Creating full checkpoint...")

    # Get the underlying model if wrapped with DDP/FSDP
    # This ensures consistent keys without 'module.' prefix
    if isinstance(model, (DDP, FSDP)):
        model_to_save = model.module
    else:
        model_to_save = model

    checkpoint = {
        "model": model_to_save.state_dict(),  # Save without 'module.' prefix for portability
        "optimizer": optimizer.state_dict(),  # CRITICAL: momentum, Adam exp_avg, etc.
        "training_state": {
            "step": step,
            "epoch": epoch,
            "batch_idx": batch_idx,
        },
        "dataloader": {
            "sampler_epoch": (
                dataloader.sampler.epoch
                if hasattr(dataloader.sampler, "epoch")
                else None
            ),
            # Add other sampler state as needed
        },
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }

    logger.info(
        f"  ✓ Checkpoint created: step={step}, epoch={epoch}, "
        f"optimizer_state_keys={len(optimizer.state_dict()['state'])}"
    )
    return checkpoint


def restore_from_checkpoint(
    state_dict: Dict[str, Any],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    dataloader,
) -> Dict[str, Any]:
    """
    Restore ALL state from checkpoint.

    This restores everything for exact reproducibility:
    - Model parameters
    - Optimizer state (momentum buffers, Adam states, etc.)
    - RNG state (torch, cuda, numpy, python)
    - Dataloader sampler state

    Args:
        state_dict: Checkpoint state dict from create_full_checkpoint
        model: Model to restore into
        optimizer: Optimizer to restore into
        dataloader: Dataloader to restore into

    Returns:
        Training state dict with step, epoch, batch_idx
    """
    import numpy as np
    import random

    logger.info("Restoring from checkpoint...")

    # DEBUG: Log checkpoint model keys and sample weight before load
    ckpt_model = state_dict["model"]
    logger.info(f"  DEBUG: Checkpoint model keys: {list(ckpt_model.keys())[:5]}...")
    if "layers.0.weight" in ckpt_model:
        logger.info(f"  DEBUG: Checkpoint layers.0.weight sum: {ckpt_model['layers.0.weight'].sum().item():.2f}")

    # Restore model parameters
    # If model is wrapped with DDP/FSDP, load into the inner module
    # This handles checkpoints saved without 'module.' prefix
    if isinstance(model, (DDP, FSDP)):
        target_model = model.module
        logger.info(f"  DEBUG: Model is DDP/FSDP, loading into .module")
        logger.info(f"  DEBUG: Model keys before load: {list(target_model.state_dict().keys())[:5]}...")
        logger.info(f"  DEBUG: Model layers.0.weight sum BEFORE: {target_model.layers[0].weight.data.sum().item():.2f}")
        model.module.load_state_dict(state_dict["model"])
        logger.info(f"  DEBUG: Model layers.0.weight sum AFTER: {target_model.layers[0].weight.data.sum().item():.2f}")
    else:
        model.load_state_dict(state_dict["model"])
    logger.info("  ✓ Model parameters restored")

    # Restore optimizer state (CRITICAL for momentum, Adam states, etc.)
    optimizer.load_state_dict(state_dict["optimizer"])
    logger.info(f"  ✓ Optimizer state restored ({len(optimizer.state_dict()['state'])} param groups)")

    # Restore RNG state for reproducibility
    torch.set_rng_state(state_dict["rng_state"]["torch"])
    if state_dict["rng_state"]["cuda"] is not None:
        torch.cuda.set_rng_state_all(state_dict["rng_state"]["cuda"])
    np.random.set_state(state_dict["rng_state"]["numpy"])
    random.setstate(state_dict["rng_state"]["python"])
    logger.info("  ✓ RNG state restored")

    # Restore dataloader sampler state
    if state_dict["dataloader"]["sampler_epoch"] is not None:
        if hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(state_dict["dataloader"]["sampler_epoch"])
            logger.info(f"  ✓ Dataloader sampler epoch restored to {state_dict['dataloader']['sampler_epoch']}")

    training_state = state_dict["training_state"]
    logger.info(
        f"  ✓ Training state restored: step={training_state['step']}, "
        f"epoch={training_state['epoch']}, batch_idx={training_state['batch_idx']}"
    )

    return training_state
