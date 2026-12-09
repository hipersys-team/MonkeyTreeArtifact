"""Checkpoint group reader for loading multi-rank checkpoints."""

from __future__ import annotations

import io
import logging
from os import PathLike
from typing import Union

import torch
import numpy as np
from torch.distributed.checkpoint import StorageReader
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner, ReadItem
from torch.distributed.checkpoint.metadata import Metadata
from torch.futures import Future

from rdma_checkpoint.server import CheckpointServer, StoredCheckpointGroup, StoredCheckpoint

logger = logging.getLogger(__name__)


class GroupCheckpointReader(StorageReader):
    """
    PyTorch DCP StorageReader that loads from a checkpoint group (multi-rank).

    Used for loading FSDP or multi-worker checkpoints where each rank saved
    its own shard to a checkpoint group. This reader loads the shard for a
    specific rank.

    Example:
        # Start server in same process
        server = CheckpointServer(host="0.0.0.0", port=13337)
        asyncio.create_task(server.start())

        # Wait for group to complete
        await server.wait_for_group_completion("migration_001", timeout=60)

        # Create group reader for this rank
        reader = GroupCheckpointReader(
            server,
            group_id="migration_001",
            rank=0,
        )
        state_dict = {"model": model.state_dict()}
        dcp.load(state_dict, storage_reader=reader)
    """

    def __init__(
        self,
        server: CheckpointServer,
        group_id: str | None = None,
        rank: int = 0,
    ):
        """
        Initialize group checkpoint reader.

        Args:
            server: Running CheckpointServer instance
            group_id: Checkpoint group ID to load (None = latest)
            rank: Rank of the shard to load
        """
        self.server = server
        self.group_id = group_id
        self.rank = rank
        self._group: StoredCheckpointGroup | None = None
        self._checkpoint: StoredCheckpoint | None = None
        self._dcp_metadata: Metadata | None = None

    def reset(self, group_id: str | None = None, rank: int | None = None) -> StorageReader:
        """Reset reader for a different checkpoint group or rank."""
        if group_id is not None:
            self.group_id = group_id
        if rank is not None:
            self.rank = rank
        self._group = None
        self._checkpoint = None
        self._dcp_metadata = None
        return self

    def set_up_storage_reader(self, metadata: Metadata, is_coordinator: bool) -> None:
        """Called before load begins."""
        # Get checkpoint group from server
        grp_id = self.group_id or self.server.latest_checkpoint_group_id
        if not grp_id:
            raise RuntimeError("No checkpoint groups available on server")

        self._group = self.server.get_checkpoint_group(grp_id)
        if not self._group:
            raise RuntimeError(f"Checkpoint group not found: {grp_id}")

        # Get shard for this rank
        self._checkpoint = self._group.shards.get(self.rank)
        if not self._checkpoint:
            raise RuntimeError(
                f"Shard not found for rank {self.rank} in group {grp_id}. "
                f"Available ranks: {list(self._group.shards.keys())}"
            )

        self.group_id = grp_id
        logger.info(
            f"Loading checkpoint group {self.group_id} shard {self.rank} "
            f"({self._checkpoint.metadata.tensor_count} tensors, "
            f"{self._checkpoint.metadata.total_bytes / 1e9:.2f} GB)"
        )

    def read_metadata(self) -> Metadata:
        """Read DCP metadata from shard."""
        if self._dcp_metadata is None:
            # Get checkpoint if not already loaded
            if self._checkpoint is None:
                grp_id = self.group_id or self.server.latest_checkpoint_group_id
                if not grp_id:
                    raise RuntimeError("No checkpoint groups available on server")

                self._group = self.server.get_checkpoint_group(grp_id)
                if not self._group:
                    raise RuntimeError(f"Checkpoint group not found: {grp_id}")

                self._checkpoint = self._group.shards.get(self.rank)
                if not self._checkpoint:
                    raise RuntimeError(
                        f"Shard not found for rank {self.rank} in group {grp_id}"
                    )

                self.group_id = grp_id

            # Deserialize DCP metadata
            buf = io.BytesIO(self._checkpoint.dcp_metadata_bytes)
            self._dcp_metadata = torch.load(buf, weights_only=False)

        return self._dcp_metadata

    def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:
        """Prepare local load plan."""
        return plan

    def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
        """Prepare global load plan."""
        return plans

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        """Read checkpoint data from shard."""
        fut = Future()

        try:
            for read_item in plan.items:
                fqn = str(read_item.storage_index.fqn)

                # Check if tensor data
                stored_tensor = self._checkpoint.tensors.get(fqn)
                if stored_tensor:
                    # TENSOR PATH: Direct numpy → torch conversion
                    header = stored_tensor.header
                    numpy_data = stored_tensor.data  # uint8 numpy array

                    # Convert to proper dtype and reshape
                    # Zero-copy: view() reinterprets bytes, torch.from_numpy creates view
                    dtype_str = header.dtype.split(".")[-1]  # e.g., "float32"
                    numpy_dtype = getattr(np, dtype_str)  # e.g., np.float32
                    tensor_data = numpy_data.view(numpy_dtype)  # Reinterpret uint8 as actual dtype
                    tensor = torch.from_numpy(tensor_data).reshape(header.shape)

                    # Get target tensor (may be on GPU)
                    target_tensor = planner.resolve_tensor(read_item)

                    # Copy to target (handles CPU→GPU if needed)
                    # This is the ONLY copy for local access
                    target_tensor.copy_(tensor)
                    planner.commit_tensor(read_item, target_tensor)

                else:
                    # BYTES PATH: Non-tensor data
                    stored_bytes = self._checkpoint.bytes_data.get(fqn)
                    if stored_bytes:
                        buf = io.BytesIO(stored_bytes.data)
                        buf.seek(0)
                        planner.load_bytes(read_item, buf)
                    else:
                        raise RuntimeError(f"Data not found: {fqn}")

            fut.set_result(None)

        except Exception as e:
            fut.set_exception(e)

        return fut

    def finish(self) -> None:
        """Cleanup after load."""
        logger.info(f"Finished loading checkpoint group {self.group_id} shard {self.rank}")
        self._group = None
        self._checkpoint = None
        self._dcp_metadata = None

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Union[str, PathLike]) -> bool:
        """Validate if checkpoint_id is supported by group storage."""
        # Reject PathLike objects (file paths not applicable)
        if isinstance(checkpoint_id, PathLike):
            return False

        # Accept non-empty strings
        if isinstance(checkpoint_id, str) and len(checkpoint_id) > 0:
            return True

        return False
