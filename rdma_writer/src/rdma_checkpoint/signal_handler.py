"""
Signal handler for migration triggers.

Handles SIGUSR1 signals that trigger worker migration, reading configuration
from a JSON file.
"""

import asyncio
import json
import logging
import os
import signal
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class MigrationConfig:
    """Configuration for a migration operation."""

    destination_host: str
    destination_port: int
    checkpoint_id: str | None = None  # Auto-generated if not provided

    # Multi-worker fields
    group_id: str | None = None  # Groups related shards together
    rank_mapping: dict[int, tuple[str, int]] | None = None  # rank -> (host, port)

    # Timing
    deadline_seconds: float = 60.0  # Max time to complete migration

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MigrationConfig":
        """Create MigrationConfig from dictionary."""
        # Handle rank_mapping conversion if present
        rank_mapping = data.get("rank_mapping")
        if rank_mapping:
            # Convert string keys to int, values to tuples
            rank_mapping = {
                int(k): tuple(v) if isinstance(v, list) else v
                for k, v in rank_mapping.items()
            }

        return cls(
            destination_host=data["destination_host"],
            destination_port=data["destination_port"],
            checkpoint_id=data.get("checkpoint_id"),
            group_id=data.get("group_id"),
            rank_mapping=rank_mapping,
            deadline_seconds=data.get("deadline_seconds", 60.0),
        )


@dataclass
class MigrationSignal:
    """Parsed migration signal data."""

    config: MigrationConfig
    triggered_at: float
    signal_file: str


class MigrationSignalHandler:
    """
    Handles SIGUSR1 signals for migration triggers.

    When SIGUSR1 is received, reads a JSON configuration file that specifies
    the migration destination and other parameters.

    Example configuration file (/tmp/migration_config_{pid}.json):
        {
          "destination_host": "192.0.2.3",
          "destination_port": 13337,
          "group_id": "migration_001",
          "deadline_seconds": 60.0
        }

    Usage:
        handler = MigrationSignalHandler(rank=0)
        handler.install()

        # In training loop:
        config = handler.check_pending()
        if config:
            # Trigger migration
            ...
    """

    def __init__(
        self,
        rank: int,
        config_path_pattern: str = "/tmp/migration_config_{pid}.json",
    ):
        """
        Initialize signal handler.

        Args:
            rank: Worker rank (used in multi-worker scenarios)
            config_path_pattern: Pattern for config file path.
                Use {pid} for process ID, {rank} for rank.
        """
        self.rank = rank
        self.config_path_pattern = config_path_pattern
        # Use threading.Event instead of asyncio.Event for signal handler compatibility
        import threading
        self._migration_pending = threading.Event()
        self._migration_config: MigrationConfig | None = None
        self._original_handlers: dict[int, Any] = {}
        self._installed = False

    def install(self) -> None:
        """Install SIGUSR1 signal handler."""
        import sys
        print(f"[SIGNAL] Rank {self.rank}: Installing signal handler for PID {os.getpid()}...", file=sys.stderr, flush=True)

        if self._installed:
            print(f"[SIGNAL] Rank {self.rank}: Already installed!", file=sys.stderr, flush=True)
            logger.warning(f"Rank {self.rank}: Signal handler already installed")
            return

        self._original_handlers[signal.SIGUSR1] = signal.signal(
            signal.SIGUSR1,
            self._handle_sigusr1
        )
        self._installed = True
        print(f"[SIGNAL] Rank {self.rank}: Handler installed successfully!", file=sys.stderr, flush=True)
        logger.info(f"Rank {self.rank}: Migration signal handler installed (SIGUSR1)")

    def uninstall(self) -> None:
        """Restore original signal handlers."""
        if not self._installed:
            return

        for sig, handler in self._original_handlers.items():
            signal.signal(sig, handler)
        self._original_handlers.clear()
        self._installed = False
        logger.info(f"Rank {self.rank}: Signal handler uninstalled")

    def _handle_sigusr1(self, signum: int, frame: Any) -> None:
        """Handle SIGUSR1 by reading config file."""
        import time
        import sys

        config_path = self.config_path_pattern.format(
            pid=os.getpid(),
            rank=self.rank,
        )

        # Debug print (always visible)
        print(f"[SIGNAL] Rank {self.rank}: SIGUSR1 received, looking for {config_path}", file=sys.stderr, flush=True)

        try:
            config_file = Path(config_path)
            if not config_file.exists():
                print(f"[SIGNAL] Rank {self.rank}: Config file NOT FOUND: {config_path}", file=sys.stderr, flush=True)
                logger.error(
                    f"Rank {self.rank}: Migration config file not found: {config_path}"
                )
                return

            print(f"[SIGNAL] Rank {self.rank}: Config file found, reading...", file=sys.stderr, flush=True)
            with open(config_file) as f:
                data = json.load(f)

            print(f"[SIGNAL] Rank {self.rank}: Config data: {data}", file=sys.stderr, flush=True)
            self._migration_config = MigrationConfig.from_dict(data)
            self._migration_pending.set()
            print(f"[SIGNAL] Rank {self.rank}: Migration pending flag SET", file=sys.stderr, flush=True)

            logger.info(
                f"Rank {self.rank}: Migration triggered! "
                f"Destination: {self._migration_config.destination_host}:"
                f"{self._migration_config.destination_port}"
            )

        except Exception as e:
            print(f"[SIGNAL] Rank {self.rank}: ERROR: {e}", file=sys.stderr, flush=True)
            logger.error(f"Rank {self.rank}: Failed to read migration config: {e}")

    async def wait_for_migration(self, timeout: float | None = None) -> MigrationConfig | None:
        """
        Async wait for migration signal.

        Args:
            timeout: Optional timeout in seconds

        Returns:
            MigrationConfig if triggered, None on timeout
        """
        import time
        start_time = time.time()
        poll_interval = 0.1  # Check every 100ms

        while True:
            if self._migration_pending.is_set():
                return self._migration_config

            if timeout and (time.time() - start_time) >= timeout:
                return None

            await asyncio.sleep(poll_interval)

    def check_pending(self) -> MigrationConfig | None:
        """
        Non-blocking check for pending migration.

        Call this at iteration boundaries to detect migration signals.

        Returns:
            MigrationConfig if triggered, None otherwise
        """
        if self._migration_pending.is_set():
            return self._migration_config
        return None

    def reset(self) -> None:
        """Reset migration pending state (for testing)."""
        self._migration_pending.clear()
        self._migration_config = None
