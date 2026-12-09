# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
MigrationTrainer - Extends TorchTitan Trainer with live migration support.

This trainer adds RDMA-based checkpoint migration capabilities:
- SIGUSR1 signal triggers migration
- Migrating worker sends checkpoint via RDMA to replacement
- Staying workers save to memory and reform process group
- Training continues seamlessly after migration

Usage:
    # On training workers (A, B, C, D):
    TRAIN_FILE="torchtitan.experiments.migration.train" ./run_train.sh

    # On replacement worker (E):
    python -m torchtitan.experiments.migration.join --config <config.toml>

    # To trigger migration:
    echo '{"destination_host": "...", "destination_port": 13337}' > /tmp/migration_config_<PID>.json
    kill -USR1 <PID>
"""

import os
import sys
import time
import torch
import torch.distributed as dist

from torchtitan.config import JobConfig
from torchtitan.distributed import ParallelDims
from torchtitan.train import main, Trainer
from torchtitan.tools.logging import logger

# Add rdma_writer to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from src.rdma_checkpoint.elastic_coordinator import ElasticMigrationCoordinator
from src.rdma_checkpoint.live_migration import ExternalBarrier, create_full_checkpoint


class MigrationTrainer(Trainer):
    """
    Trainer with live migration support via RDMA checkpoint transfer.

    Extends the base TorchTitan Trainer to add:
    - Signal handler for migration triggers (SIGUSR1)
    - RDMA checkpoint transfer for migrating workers
    - Process group reformation for staying workers
    """

    def __init__(self, job_config: JobConfig):
        super().__init__(job_config)

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        # Install migration signal handler
        self.migration_coordinator = ElasticMigrationCoordinator(
            rank=self.rank,
            world_size=self.world_size
        )
        self.migration_coordinator.install_signal_handler()

        logger.info(
            f"[Rank {self.rank}] MigrationTrainer initialized. "
            f"To trigger migration: kill -USR1 {os.getpid()}"
        )

        # Migration config - can be set via job_config or environment
        self.rendezvous_host = os.environ.get(
            "MIGRATION_RENDEZVOUS_HOST",
            job_config.comm.init_timeout_seconds  # Fallback, will be overridden
        )
        self.rendezvous_port = int(os.environ.get("MIGRATION_RENDEZVOUS_PORT", "29501"))
        self.new_master_addr = os.environ.get("MIGRATION_NEW_MASTER_ADDR", "")
        self.new_master_port = int(os.environ.get("MIGRATION_NEW_MASTER_PORT", "29502"))

    def check_migration_triggered(self) -> dict | None:
        """
        Check if migration was triggered on ANY rank and broadcast to all.

        Returns:
            Migration config dict if triggered, None otherwise
        """
        # Check local migration signal
        local_migration = self.migration_coordinator.check_migration_triggered()

        # Gather migration status from ALL ranks
        all_migration_info = [None] * self.world_size
        my_migration_info = None
        if local_migration:
            my_migration_info = {
                "destination_host": local_migration.destination_host,
                "destination_port": local_migration.destination_port,
                "triggered_by_rank": self.rank,
            }
        dist.all_gather_object(all_migration_info, my_migration_info)

        # Check if ANY rank triggered migration
        for info in all_migration_info:
            if info is not None:
                return info
        return None

    def on_demand_checkpoint(self) -> bool:
        """
        Override to check for migration signal instead of file-based checkpoint.

        This is called every training step in the main loop.
        """
        migration_info = self.check_migration_triggered()
        if migration_info is None:
            return False

        # Migration triggered!
        dest_host = migration_info["destination_host"]
        dest_port = migration_info["destination_port"]
        triggered_by = migration_info.get("triggered_by_rank", 0)

        logger.info(
            f"\n[Rank {self.rank}] Migration triggered by rank {triggered_by}!"
            f"\n  Destination: {dest_host}:{dest_port}"
        )

        # Determine role: rank 0 migrates, others stay
        is_migrating = (self.rank == 0)

        if is_migrating:
            logger.info(f"  [Rank {self.rank}] I am MIGRATING -> sending checkpoint to replacement")
        else:
            logger.info(f"  [Rank {self.rank}] I am STAYING -> saving checkpoint to memory")

        # Handle migration
        self.handle_migration(dest_host, dest_port, is_migrating)

        return True  # Exit training loop

    def handle_migration(self, dest_host: str, dest_port: int, is_migrating: bool):
        """
        Handle migration event.

        For migrating worker (rank 0):
            1. Sync with all workers
            2. Destroy process group
            3. Send checkpoint via RDMA
            4. Exit

        For staying workers (rank 1, 2, 3):
            1. Sync with all workers
            2. Destroy process group
            3. Save checkpoint to memory
            4. Wait for replacement worker
            5. Reform process group
            6. Continue training
        """
        from torch.distributed import checkpoint as dcp

        # Step 1: Sync before checkpoint
        logger.info(f"  [Rank {self.rank}] Syncing before checkpoint...")
        dist.barrier()

        # Step 2: Create checkpoint state dict
        # Get model from model_parts (TorchTitan stores model in a list for pipeline parallel)
        model = self.model_parts[0]
        optimizer = self.optimizers.optimizers[0]  # Get first optimizer

        checkpoint = create_full_checkpoint(
            model=model,
            optimizer=optimizer,
            dataloader=self.dataloader,
            step=self.step,
            epoch=0,  # TorchTitan doesn't track epochs the same way
            batch_idx=0,
        )

        # Step 3: Destroy process group
        logger.info(f"  [Rank {self.rank}] Destroying process group...")
        dist.destroy_process_group()

        # Step 4: Save checkpoint based on role
        if is_migrating:
            self._send_checkpoint_rdma(checkpoint, dest_host, dest_port)
            self._signal_checkpoint_complete_and_exit(dest_host)
        else:
            self._save_checkpoint_memory(checkpoint)
            self._wait_and_reform(checkpoint, dest_host, dest_port)

    def _send_checkpoint_rdma(self, checkpoint: dict, dest_host: str, dest_port: int):
        """Send checkpoint to replacement worker via RDMA."""
        from torch.distributed import checkpoint as dcp
        from src.rdma_checkpoint.writer import RDMACheckpointWriter

        logger.info(f"  [Rank {self.rank}] Sending checkpoint to {dest_host}:{dest_port}...")

        writer = RDMACheckpointWriter(remote_host=dest_host, remote_port=dest_port)
        dcp.save(checkpoint, storage_writer=writer)

        logger.info(f"  [Rank {self.rank}] Checkpoint sent!")

    def _signal_checkpoint_complete_and_exit(self, rendezvous_host: str):
        """Signal completion and exit (for migrating worker)."""
        # Use rank 0's original IP for the first barrier
        barrier = ExternalBarrier(
            host=rendezvous_host,
            port=self.rendezvous_port,
            world_size=self.world_size,
            rank=self.rank,
            is_master=True,  # Migrating worker is master
        )
        barrier.barrier("checkpoint_complete")

        logger.info(f"  [Rank {self.rank}] Exiting...")
        sys.exit(0)

    def _save_checkpoint_memory(self, checkpoint: dict):
        """Save checkpoint to memory (for staying workers)."""
        logger.info(f"  [Rank {self.rank}] Saving checkpoint to memory...")
        self._saved_checkpoint = checkpoint
        logger.info(f"  [Rank {self.rank}] Checkpoint saved to memory")

    def _wait_and_reform(self, checkpoint: dict, dest_host: str, dest_port: int):
        """Wait for replacement and reform process group (for staying workers)."""
        # Wait for all original workers to complete checkpoint
        # Use a staying worker's IP as rendezvous
        my_hostname = os.environ.get("HOSTNAME", "localhost")

        barrier = ExternalBarrier(
            host=my_hostname,  # Use first staying worker as master
            port=self.rendezvous_port,
            world_size=self.world_size,
            rank=self.rank,
            is_master=(self.rank == 1),  # Rank 1 becomes master after rank 0 leaves
        )
        barrier.barrier("checkpoint_complete")
        logger.info(f"  [Rank {self.rank}] All workers completed checkpoint")

        # Calculate new rank (shift down since rank 0 left)
        new_rank = self.rank - 1
        logger.info(f"  [Rank {self.rank}] I am now rank {new_rank}, waiting for replacement worker...")

        # Wait for replacement worker (E) to be ready
        # E will create the barrier as master
        barrier2 = ExternalBarrier(
            host=dest_host,  # E's IP - where the barrier master is
            port=self.rendezvous_port,
            world_size=self.world_size,
            rank=new_rank,
            is_master=False,
        )
        barrier2.barrier("new_worker_ready", timeout=120.0)
        logger.info(f"  [Rank {new_rank}] Replacement worker is ready!")
        self._restoration_complete_time = time.perf_counter()

        # Reform process group
        logger.info(f"  [Rank {new_rank}] Initializing new process group...")
        init_method = f"tcp://{self.new_master_addr}:{self.new_master_port}"
        logger.info(f"    init_method: {init_method}")

        dist.init_process_group(
            backend="nccl",
            init_method=init_method,
            world_size=self.world_size,
            rank=new_rank,
        )
        logger.info(f"  [Rank {new_rank}] Process group initialized!")

        # Restore model and optimizer from checkpoint
        self._restore_and_continue(checkpoint, new_rank)

    def _restore_and_continue(self, checkpoint: dict, new_rank: int):
        """Restore from checkpoint and continue training."""
        from torch.nn.parallel import DistributedDataParallel as DDP
        from src.rdma_checkpoint.live_migration import restore_from_checkpoint

        # Get model (unwrap if needed)
        model = self.model_parts[0]
        if hasattr(model, 'module'):
            model = model.module

        # Restore model weights BEFORE DDP wrapping
        logger.info(f"  [Rank {new_rank}] Restoring model weights...")
        model.load_state_dict(checkpoint["model"])

        # Re-wrap with DDP
        model = DDP(model)
        self.model_parts[0] = model

        # Restore optimizer
        optimizer = self.optimizers.optimizers[0]
        optimizer.load_state_dict(checkpoint["optimizer"])

        # Restore training state
        self.step = checkpoint["training_state"]["step"]

        # Continue training
        logger.info(f"  [Rank {new_rank}] Resuming training from step {self.step}...")
        self.train()

    def train_step(self, data_iterator):
        """Override to measure time from restoration to first iteration."""
        # Check if this is first step after restoration
        if hasattr(self, '_restoration_complete_time') and self._restoration_complete_time is not None:
            time_to_first_step = time.perf_counter() - self._restoration_complete_time
            logger.info(f"[Rank {dist.get_rank()}] Time from restoration complete to first iteration: {time_to_first_step:.3f}s")
            self._restoration_complete_time = None  # Clear so we only log once

        return super().train_step(data_iterator)


if __name__ == "__main__":
    main(MigrationTrainer)
