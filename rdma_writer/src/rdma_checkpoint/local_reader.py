"""Local checkpoint reader for same-machine loading."""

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

from rdma_checkpoint.server import CheckpointServer, StoredCheckpoint

logger = logging.getLogger(__name__)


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
            result[fqn] = value.size()
    return result


class LocalCheckpointReader(StorageReader):
    """
    PyTorch DCP StorageReader that loads checkpoints from a local
    CheckpointServer instance running in the same process.

    This is optimized for same-machine migration scenarios where the
    server and reader are on the same host. It avoids all network/IPC
    overhead by directly accessing the server's in-memory checkpoint storage.

    Example:
        # Start server in same process
        server = CheckpointServer(host="0.0.0.0", port=13337)
        asyncio.create_task(server.start())

        # Create local reader
        reader = LocalCheckpointReader(server, checkpoint_id="ckpt_123")
        state_dict = {"model": model.state_dict()}
        dcp.load(state_dict, storage_reader=reader)
    """

    def __init__(
        self,
        server: CheckpointServer,
        checkpoint_id: str | None = None,
        state_dict: dict | None = None,
    ):
        """
        Initialize local checkpoint reader.

        Args:
            server: Running CheckpointServer instance
            checkpoint_id: Checkpoint ID to load (None = latest)
            state_dict: Current state dict with ShardedTensors (to get full tensor sizes)
        """
        import time
        self.server = server
        self.checkpoint_id = checkpoint_id
        self._state_dict = state_dict
        self._checkpoint: StoredCheckpoint | None = None
        self._dcp_metadata: Metadata | None = None
        self._timing: dict[str, float] = {}
        self._init_time = time.perf_counter()

    def reset(self, checkpoint_id: str | None = None) -> StorageReader:
        """Reset reader for a different checkpoint."""
        self.checkpoint_id = checkpoint_id
        self._checkpoint = None
        self._dcp_metadata = None
        return self

    def set_up_storage_reader(self, metadata: Metadata, is_coordinator: bool) -> None:
        """Called before load begins."""
        import time
        start = time.perf_counter()

        # Get checkpoint from server
        ckpt_id = self.checkpoint_id or self.server.latest_checkpoint_id
        if not ckpt_id:
            raise RuntimeError("No checkpoints available on server")

        self._checkpoint = self.server.get_checkpoint(ckpt_id)
        if not self._checkpoint:
            raise RuntimeError(f"Checkpoint not found: {ckpt_id}")

        self.checkpoint_id = ckpt_id
        self._timing['set_up_storage_reader'] = (time.perf_counter() - start) * 1000
        self._timing['time_to_setup'] = (time.perf_counter() - self._init_time) * 1000
        logger.info(
            f"Loading local checkpoint {self.checkpoint_id} "
            f"({self._checkpoint.metadata.tensor_count} tensors, "
            f"{self._checkpoint.metadata.total_bytes / 1e9:.2f} GB)"
        )
        logger.info(f"DCP timing: time from init to set_up_storage_reader: {self._timing['time_to_setup']:.1f}ms")

    def read_metadata(self) -> Metadata:
        """Read DCP metadata from server, fixing tensor sizes from state_dict."""
        import time
        start = time.perf_counter()

        if self._dcp_metadata is None:
            # Get checkpoint if not already loaded
            if self._checkpoint is None:
                ckpt_id = self.checkpoint_id or self.server.latest_checkpoint_id
                if not ckpt_id:
                    raise RuntimeError("No checkpoints available on server")

                self._checkpoint = self.server.get_checkpoint(ckpt_id)
                if not self._checkpoint:
                    raise RuntimeError(f"Checkpoint not found: {ckpt_id}")

                self.checkpoint_id = ckpt_id

            # Deserialize stored DCP metadata
            buf = io.BytesIO(self._checkpoint.dcp_metadata_bytes)
            stored_metadata = torch.load(buf, weights_only=False)

            # If we have state_dict, fix tensor sizes to match current ShardedTensor.size()
            if self._state_dict:
                self._dcp_metadata = self._fix_metadata_sizes(stored_metadata)
            else:
                self._dcp_metadata = stored_metadata

        self._timing['read_metadata'] = (time.perf_counter() - start) * 1000
        logger.info(f"DCP timing: read_metadata took {self._timing['read_metadata']:.1f}ms")
        return self._dcp_metadata

    def _fix_metadata_sizes(self, stored_metadata: Metadata) -> Metadata:
        """Fix tensor sizes in metadata to match current state_dict."""
        from torch.distributed.checkpoint.metadata import (
            Metadata,
            TensorStorageMetadata,
            ChunkStorageMetadata,
        )

        # Build FQN -> full_size mapping using recursive flattening
        full_sizes = _flatten_state_dict_to_sizes(self._state_dict)

        # Create new metadata with fixed sizes
        new_state_dict_metadata = {}
        for fqn, meta in stored_metadata.state_dict_metadata.items():
            if isinstance(meta, TensorStorageMetadata) and fqn in full_sizes:
                # Use full size from current state_dict
                new_state_dict_metadata[fqn] = TensorStorageMetadata(
                    properties=meta.properties,
                    size=full_sizes[fqn],  # FIXED: use full size
                    chunks=meta.chunks,  # Keep original chunk info
                )
            else:
                new_state_dict_metadata[fqn] = meta

        return Metadata(state_dict_metadata=new_state_dict_metadata)

    def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:
        """Prepare local load plan."""
        import time
        start = time.perf_counter()
        result = plan
        self._timing['prepare_local_plan'] = (time.perf_counter() - start) * 1000
        logger.info(f"DCP timing: prepare_local_plan took {self._timing['prepare_local_plan']:.1f}ms")
        return result

    def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
        """Prepare global load plan."""
        import time
        start = time.perf_counter()
        result = plans
        self._timing['prepare_global_plan'] = (time.perf_counter() - start) * 1000
        logger.info(f"DCP timing: prepare_global_plan took {self._timing['prepare_global_plan']:.1f}ms")
        return result

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        """Read checkpoint data from local server memory."""
        import time
        read_data_start = time.perf_counter()
        time_to_read_data = (read_data_start - self._init_time) * 1000
        logger.info(f"DCP timing: time from init to read_data: {time_to_read_data:.1f}ms")
        fut = Future()

        try:
            total_copy_time = 0.0
            total_bytes_copied = 0
            tensor_count = 0

            # DEBUG: Log available tensors in checkpoint
            logger.info(f"DEBUG: Available tensor FQNs in checkpoint: {list(self._checkpoint.tensors.keys())[:5]}...")
            logger.info(f"DEBUG: Load plan has {len(plan.items)} items")

            for read_item in plan.items:
                fqn = str(read_item.storage_index.fqn)

                # Check if tensor data
                stored_tensor = self._checkpoint.tensors.get(fqn)
                if stored_tensor:
                    logger.debug(f"Found tensor for FQN: {fqn}")
                    # TENSOR PATH: Direct numpy → torch conversion
                    header = stored_tensor.header
                    numpy_data = stored_tensor.data  # uint8 numpy array

                    # Convert to proper dtype and reshape
                    dtype_str = header.dtype.split(".")[-1]  # e.g., "float32" or "bfloat16"

                    # Direct bytes → torch for ALL dtypes (including bfloat16)
                    # No .clone() needed - we copy directly into the already-allocated target
                    torch_dtype = getattr(torch, dtype_str)
                    cpu_tensor = torch.frombuffer(numpy_data, dtype=torch_dtype).reshape(header.shape)

                    # Get target tensor (already allocated on GPU by FSDP)
                    target_tensor = planner.resolve_tensor(read_item)

                    # Direct copy to GPU - only 1 copy total
                    copy_start = time.perf_counter()
                    target_tensor.copy_(cpu_tensor)
                    if target_tensor.is_cuda:
                        torch.cuda.synchronize()  # Wait for async copy to complete
                    copy_time = time.perf_counter() - copy_start
                    total_copy_time += copy_time
                    total_bytes_copied += cpu_tensor.numel() * cpu_tensor.element_size()
                    tensor_count += 1

                    planner.commit_tensor(read_item, target_tensor)

                    # DEBUG: Log first model tensor weight sum
                    if fqn == "model.layers.0.weight":
                        logger.info(f"DEBUG: Loaded model.layers.0.weight, sum={target_tensor.sum().item():.2f}")

                else:
                    # BYTES PATH: Non-tensor data
                    stored_bytes = self._checkpoint.bytes_data.get(fqn)
                    if stored_bytes:
                        buf = io.BytesIO(stored_bytes.data)
                        buf.seek(0)
                        planner.load_bytes(read_item, buf)
                    else:
                        raise RuntimeError(f"Data not found: {fqn}")

            # Log copy performance
            if tensor_count > 0:
                throughput = (total_bytes_copied / 1e9) / total_copy_time if total_copy_time > 0 else 0
                logger.info(
                    f"Tensor copy: {tensor_count} tensors, {total_bytes_copied / 1e6:.1f} MB "
                    f"in {total_copy_time * 1000:.1f}ms ({throughput:.2f} GB/s)"
                )

            fut.set_result(None)

        except Exception as e:
            fut.set_exception(e)

        return fut

    def finish(self) -> None:
        """Cleanup after load."""
        import time
        total_time = (time.perf_counter() - self._init_time) * 1000
        logger.info(f"Finished loading checkpoint {self.checkpoint_id}")
        logger.info(f"DCP timing summary: total={total_time:.1f}ms, breakdown: {self._timing}")
        self._checkpoint = None
        self._dcp_metadata = None

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Union[str, PathLike]) -> bool:
        """Validate if checkpoint_id is supported by local storage."""
        # Reject PathLike objects (file paths not applicable)
        if isinstance(checkpoint_id, PathLike):
            return False

        # Accept non-empty strings
        if isinstance(checkpoint_id, str) and len(checkpoint_id) > 0:
            return True

        return False
