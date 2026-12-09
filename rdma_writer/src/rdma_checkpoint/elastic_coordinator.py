"""
Coordinator for elastic migration with PyTorch Elastic.

Handles:
1. Signal-based migration triggers
2. Coordination between source/destination workers (Phase 2: multi-worker)
3. Integration with torch.distributed for barriers (Phase 2)
4. Checkpoint execution and worker exit
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import torch.distributed.checkpoint as dcp

from .signal_handler import MigrationConfig, MigrationSignalHandler
from .writer import RDMACheckpointWriter
from .server import CheckpointServer

logger = logging.getLogger(__name__)


class MigrationPhase(Enum):
    """Phases of the migration process."""
    IDLE = "idle"
    TRIGGERED = "triggered"
    CHECKPOINTING = "checkpointing"
    TRANSFERRING = "transferring"
    COMPLETING = "completing"
    DONE = "done"
    FAILED = "failed"


@dataclass
class MigrationState:
    """Current migration state."""
    phase: MigrationPhase = MigrationPhase.IDLE
    config: MigrationConfig | None = None
    checkpoint_id: str | None = None
    group_id: str | None = None
    started_at: float | None = None
    completed_at: float | None = None
    error: str | None = None


class ElasticMigrationCoordinator:
    """
    Coordinates migration for PyTorch Elastic training.

    This coordinator handles:
    1. Signal installation and migration trigger detection
    2. Checkpoint saving via RDMA
    3. Clean worker exit for elastic restart

    Phase 1 (MVP): Single-worker support
    Phase 2: Multi-worker coordination via TCPStore

    Usage (source worker):
        coordinator = ElasticMigrationCoordinator(
            rank=0,
            world_size=1,
        )
        coordinator.install_signal_handler()

        for batch in dataloader:
            # Training step...

            # Check for migration at iteration boundaries
            migration = coordinator.check_migration_triggered()
            if migration:
                coordinator.execute_migration(
                    state_dict=get_state_dict(),
                )
                sys.exit(0)  # Clean exit triggers elastic restart
    """

    def __init__(
        self,
        rank: int,
        world_size: int,
        config_path_pattern: str = "/tmp/migration_config_{pid}.json",
    ):
        """
        Initialize migration coordinator.

        Args:
            rank: Worker rank
            world_size: Total number of workers
            config_path_pattern: Pattern for migration config file
        """
        self.rank = rank
        self.world_size = world_size
        self.config_path_pattern = config_path_pattern

        self._state = MigrationState()
        self._signal_handler = MigrationSignalHandler(
            rank=rank,
            config_path_pattern=config_path_pattern,
        )

    def install_signal_handler(self) -> None:
        """Install SIGUSR1 handler for migration triggers."""
        self._signal_handler.install()
        logger.info(f"Rank {self.rank}: Migration signal handler installed")

    def check_migration_triggered(self) -> MigrationConfig | None:
        """
        Non-blocking check for pending migration.

        Call this at iteration boundaries to detect migration signals.
        Returns migration config if triggered, None otherwise.
        """
        config = self._signal_handler.check_pending()
        if config:
            self._state.phase = MigrationPhase.TRIGGERED
            self._state.config = config
            self._state.started_at = time.time()

            logger.info(
                f"Rank {self.rank}: Migration triggered to "
                f"{config.destination_host}:{config.destination_port}"
            )

        return config

    def execute_migration(
        self,
        state_dict: dict,
        on_checkpoint_complete: Callable | None = None,
    ) -> None:
        """
        Execute the migration: save checkpoint via RDMA.

        Args:
            state_dict: State dict to checkpoint (model, optimizer, etc.)
            on_checkpoint_complete: Optional callback after successful checkpoint

        Raises:
            RuntimeError: If no migration config (check_migration_triggered() not called)
        """
        config = self._state.config
        if not config:
            raise RuntimeError(
                "No migration config - was check_migration_triggered() called?"
            )

        self._state.phase = MigrationPhase.CHECKPOINTING

        # Generate group ID if not provided
        group_id = config.group_id or f"migration_{int(time.time() * 1000)}"
        self._state.group_id = group_id

        # Phase 1 (MVP): Single worker, no barrier coordination needed
        # Phase 2 will add coordinate_migration_barrier() here

        self._state.phase = MigrationPhase.TRANSFERRING

        # Get destination for this rank
        if config.rank_mapping and self.rank in config.rank_mapping:
            dest_host, dest_port = config.rank_mapping[self.rank]
        else:
            dest_host = config.destination_host
            dest_port = config.destination_port

        # Generate checkpoint ID
        checkpoint_id = config.checkpoint_id or f"{group_id}_rank_{self.rank}"
        self._state.checkpoint_id = checkpoint_id

        # Create writer (Phase 1: no group params yet)
        writer = RDMACheckpointWriter(
            remote_host=dest_host,
            remote_port=dest_port,
            checkpoint_id=checkpoint_id,
        )

        # Save checkpoint
        logger.info(
            f"Rank {self.rank}: Saving checkpoint to {dest_host}:{dest_port}"
        )
        dcp.save(state_dict, storage_writer=writer)

        self._state.phase = MigrationPhase.COMPLETING

        # Phase 2 will add store completion signaling here

        if on_checkpoint_complete:
            on_checkpoint_complete()

        self._state.phase = MigrationPhase.DONE
        self._state.completed_at = time.time()

        duration = self._state.completed_at - self._state.started_at
        logger.info(
            f"Rank {self.rank}: Migration complete to {dest_host}:{dest_port} "
            f"in {duration:.2f}s"
        )

    @property
    def migration_state(self) -> MigrationState:
        """Get current migration state."""
        return self._state


class MigrationReceiver:
    """
    Destination-side component for receiving migrated checkpoints.

    Runs alongside CheckpointServer to:
    1. Wait for checkpoint to arrive
    2. Signal readiness once checkpoint is complete

    Phase 1 (MVP): Wait for single checkpoint
    Phase 2: Wait for complete checkpoint groups

    Usage (single checkpoint):
        server = CheckpointServer(...)
        await server.start()

        receiver = MigrationReceiver(server)

        # Wait for checkpoint
        checkpoint_id = await receiver.wait_for_migration(timeout=60)

        # Load checkpoint (using LocalCheckpointReader)
        from .local_reader import LocalCheckpointReader
        reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)
        dcp.load(state_dict, storage_reader=reader)

    Usage (checkpoint group):
        server = CheckpointServer(...)
        await server.start()

        receiver = MigrationReceiver(server)

        # Wait for checkpoint group
        group_id = await receiver.wait_for_group_migration(timeout=60)

        # Load checkpoint from group
        from .group_reader import GroupCheckpointReader
        reader = GroupCheckpointReader(server, group_id=group_id, rank=0)
        dcp.load(state_dict, storage_reader=reader)
    """

    def __init__(
        self,
        server: CheckpointServer,
        expected_checkpoint_id: str | None = None,
        expected_group_id: str | None = None,
    ):
        """
        Initialize migration receiver.

        Args:
            server: CheckpointServer instance
            expected_checkpoint_id: Optional specific checkpoint ID to wait for
            expected_group_id: Optional specific group ID to wait for
        """
        self.server = server
        self.expected_checkpoint_id = expected_checkpoint_id
        self.expected_group_id = expected_group_id

    async def wait_for_migration(
        self,
        timeout: float = 60.0,
    ) -> str:
        """
        Wait for a checkpoint to arrive.

        Args:
            timeout: Max wait time in seconds

        Returns:
            checkpoint_id of completed checkpoint

        Raises:
            TimeoutError: If no checkpoint arrives within timeout
        """
        deadline = time.time() + timeout

        if self.expected_checkpoint_id:
            # Wait for specific checkpoint
            while time.time() < deadline:
                if self.expected_checkpoint_id in self.server._checkpoints:
                    ckpt = self.server._checkpoints[self.expected_checkpoint_id]
                    if ckpt.complete:
                        logger.info(
                            f"Received expected checkpoint: {self.expected_checkpoint_id}"
                        )
                        return self.expected_checkpoint_id
                await asyncio.sleep(0.1)

            raise TimeoutError(
                f"Timeout waiting for checkpoint {self.expected_checkpoint_id}"
            )

        # Wait for any checkpoint
        while time.time() < deadline:
            # Check for most recent complete checkpoint
            if self.server._checkpoints:
                # Get the latest checkpoint (OrderedDict maintains insertion order)
                latest_id = next(reversed(self.server._checkpoints.keys()))
                ckpt = self.server._checkpoints[latest_id]
                if ckpt.complete:
                    logger.info(f"Received checkpoint: {latest_id}")
                    return latest_id

            await asyncio.sleep(0.1)

        raise TimeoutError("Timeout waiting for checkpoint")

    async def wait_for_group_migration(
        self,
        timeout: float = 60.0,
    ) -> str:
        """
        Wait for a checkpoint group to arrive.

        Args:
            timeout: Max wait time in seconds

        Returns:
            group_id of completed checkpoint group

        Raises:
            TimeoutError: If no checkpoint group arrives within timeout
        """
        deadline = time.time() + timeout

        if self.expected_group_id:
            # Wait for specific group
            while time.time() < deadline:
                if self.expected_group_id in self.server._checkpoint_groups:
                    group = self.server._checkpoint_groups[self.expected_group_id]
                    if group.complete:
                        logger.info(
                            f"Received expected checkpoint group: {self.expected_group_id}"
                        )
                        return self.expected_group_id
                await asyncio.sleep(0.1)

            raise TimeoutError(
                f"Timeout waiting for checkpoint group {self.expected_group_id}"
            )

        # Wait for any checkpoint group
        while time.time() < deadline:
            # Check for most recent complete checkpoint group
            if self.server._checkpoint_groups:
                # Get the latest group (OrderedDict maintains insertion order)
                latest_id = next(reversed(self.server._checkpoint_groups.keys()))
                group = self.server._checkpoint_groups[latest_id]
                if group.complete:
                    logger.info(f"Received checkpoint group: {latest_id}")
                    return latest_id

            await asyncio.sleep(0.1)

        raise TimeoutError("Timeout waiting for checkpoint group")
