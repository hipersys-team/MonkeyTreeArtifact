"""In-memory checkpoint reader for DCP collective participation."""

from __future__ import annotations
import io
from typing import Dict, Any

import torch
from torch.distributed.checkpoint import StorageReader
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner, ReadItem
from torch.distributed.checkpoint.metadata import Metadata
from torch.futures import Future


def _fix_metadata_sizes(stored_metadata: "Metadata", full_sizes: dict) -> "Metadata":
    """Fix tensor sizes in stored metadata to match current state_dict.

    The stored metadata from dcp.save() has shard sizes, but we need full sizes
    for DCP to correctly coordinate the load across ranks.

    Args:
        stored_metadata: DCP Metadata from checkpoint
        full_sizes: Dict mapping FQN -> full tensor size from current state_dict

    Returns:
        New Metadata with corrected sizes
    """
    from torch.distributed.checkpoint.metadata import (
        Metadata,
        TensorStorageMetadata,
    )

    new_state_dict_metadata = {}
    for fqn, meta in stored_metadata.state_dict_metadata.items():
        if isinstance(meta, TensorStorageMetadata) and fqn in full_sizes:
            # Fix size to match current state_dict's full tensor size
            new_state_dict_metadata[fqn] = TensorStorageMetadata(
                properties=meta.properties,
                size=torch.Size(full_sizes[fqn]),  # Use full size
                chunks=meta.chunks,  # Keep original chunk info
            )
        else:
            # Keep as-is (BytesStorageMetadata or unknown FQNs)
            new_state_dict_metadata[fqn] = meta

    return Metadata(state_dict_metadata=new_state_dict_metadata)


def _flatten_state_dict_to_sizes(state_dict: dict, prefix: str = "") -> dict:
    """Recursively flatten nested state_dict to get FQN -> size mapping.

    Handles deeply nested structures like optimizer state:
    {"optim": {"state": {param_fqn: {"exp_avg": tensor, ...}}}}
    → {"optim.state.param_fqn.exp_avg": tensor.size(), ...}
    """
    result = {}
    for key, value in state_dict.items():
        fqn = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            # Recurse into nested dicts
            result.update(_flatten_state_dict_to_sizes(value, fqn))
        elif hasattr(value, 'size'):
            # It's a tensor-like object (Tensor, ShardedTensor, DTensor)
            result[fqn] = tuple(value.size())
    return result


class InMemoryCheckpointReader(StorageReader):
    """
    DCP StorageReader that reads from in-memory tensors.
    Used by staying workers to participate in DCP collectives
    while loading from their already-cached checkpoint data.
    """

    def __init__(
        self,
        tensors: Dict[str, torch.Tensor],
        metadata: Metadata | None = None,
        shard_metadata: Dict[str, dict] | None = None,
        bytes_data: Dict[str, bytes] | None = None,
    ):
        """
        Args:
            tensors: Dict mapping FQN to tensor data
            metadata: DCP metadata (can be None, will be created from tensors)
            shard_metadata: Dict mapping FQN to shard info (full_size, shard_offsets, shard_sizes)
                           Used to generate proper DCP metadata for sharded tensors
            bytes_data: Dict mapping FQN to pickled bytes for non-tensor data (scalars like lr, betas, eps)
        """
        self._tensors = tensors
        self._metadata = metadata
        self._shard_metadata = shard_metadata or {}
        self._bytes_data = bytes_data or {}

    def reset(self, checkpoint_id=None):
        return self

    def set_up_storage_reader(self, metadata: Metadata, is_coordinator: bool) -> None:
        pass

    def read_metadata(self) -> Metadata:
        # If no metadata provided, create metadata from tensors and shard_metadata
        if self._metadata is None:
            from torch.distributed.checkpoint.metadata import (
                Metadata,
                STATE_DICT_TYPE,
                TensorStorageMetadata,
                ChunkStorageMetadata,
                BytesStorageMetadata,
            )

            state_dict_metadata: STATE_DICT_TYPE = {}
            for fqn, tensor in self._tensors.items():
                # Check if we have shard metadata for this tensor
                if fqn in self._shard_metadata:
                    meta = self._shard_metadata[fqn]
                    full_size = torch.Size(meta["full_size"])
                    offsets = torch.Size(meta["shard_offsets"])
                    sizes = torch.Size(meta["shard_sizes"])
                else:
                    # Fallback: treat as full tensor (for regular non-sharded tensors)
                    full_size = tensor.size()
                    offsets = torch.Size([0] * tensor.dim())
                    sizes = tensor.size()

                state_dict_metadata[fqn] = TensorStorageMetadata(
                    properties=tensor,  # Uses tensor for dtype/shape info
                    size=full_size,  # Use FULL size, not shard size
                    chunks=[
                        ChunkStorageMetadata(
                            offsets=offsets,  # Proper shard offset
                            sizes=sizes,      # Shard size
                        )
                    ],
                )

            # Add bytes metadata entries for non-tensor data (param_groups scalars)
            for fqn in self._bytes_data.keys():
                state_dict_metadata[fqn] = BytesStorageMetadata()

            self._metadata = Metadata(state_dict_metadata=state_dict_metadata)

        return self._metadata

    def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:
        return plan

    def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
        return plans

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        fut = Future()
        try:
            for read_item in plan.items:
                fqn = str(read_item.storage_index.fqn)
                if fqn in self._tensors:
                    target = planner.resolve_tensor(read_item)
                    target.copy_(self._tensors[fqn])
                    planner.commit_tensor(read_item, target)
                elif fqn in self._bytes_data:
                    # BYTES PATH: Handle non-tensor data (scalars like lr, betas, eps)
                    buf = io.BytesIO(self._bytes_data[fqn])
                    buf.seek(0)
                    planner.load_bytes(read_item, buf)
            fut.set_result(None)
        except Exception as e:
            fut.set_exception(e)
        return fut

    def finish(self) -> None:
        pass

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id) -> bool:
        return True

    @classmethod
    def from_dcp_save(cls, checkpoint_data: dict, state_dict: dict = None) -> "InMemoryCheckpointReader":
        """Create reader from InMemoryStorageWriter.get_checkpoint() output.

        The checkpoint_data dict contains:
        - "__metadata__": DCP Metadata object
        - FQN keys: tensor data or bytes data

        Args:
            checkpoint_data: Output from InMemoryStorageWriter.get_checkpoint()
            state_dict: Current state dict with ShardedTensors (to get full tensor sizes).
        """
        stored_metadata = checkpoint_data.get("__metadata__")

        tensors = {}
        bytes_data = {}
        shard_metadata = {}

        # Build FQN -> full_size mapping from state_dict
        full_sizes = {}
        if state_dict:
            full_sizes = _flatten_state_dict_to_sizes(state_dict)

        for fqn, data in checkpoint_data.items():
            if fqn == "__metadata__":
                continue
            if isinstance(data, torch.Tensor):
                tensors[fqn] = data

                # Build shard_metadata with correct full size
                if fqn in full_sizes:
                    # Get offsets from stored metadata (these are correct)
                    offsets = [0] * data.dim()
                    if stored_metadata and fqn in stored_metadata.state_dict_metadata:
                        tensor_meta = stored_metadata.state_dict_metadata[fqn]
                        if tensor_meta.chunks:
                            offsets = list(tensor_meta.chunks[0].offsets)

                    shard_metadata[fqn] = {
                        "full_size": list(full_sizes[fqn]),
                        "shard_offsets": offsets,
                        "shard_sizes": list(data.size()),
                    }
            else:
                # Bytes data (already in torch.save format from DCP)
                bytes_data[fqn] = data

        # Fix sizes in stored metadata rather than regenerating from scratch
        # This preserves global FQN information (including items saved by other ranks)
        # Use stored metadata (global) - fix sizes if possible, otherwise use as-is
        fixed_metadata = stored_metadata  # Use global metadata even without size fixes
        if stored_metadata and full_sizes:
            fixed_metadata = _fix_metadata_sizes(stored_metadata, full_sizes)

        return cls(tensors=tensors, metadata=fixed_metadata, shard_metadata=shard_metadata, bytes_data=bytes_data)
