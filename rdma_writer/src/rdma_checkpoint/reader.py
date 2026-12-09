"""RDMA-based StorageReader for PyTorch DCP."""

from __future__ import annotations

import asyncio
import io
from os import PathLike
from typing import Any, Union
import logging

import torch
from torch.distributed.checkpoint import StorageReader
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner, ReadItem
from torch.distributed.checkpoint.metadata import Metadata, MetadataIndex
from torch.futures import Future

from rdma_checkpoint.protocol import (
    MessageType,
    TensorHeader,
    BytesHeader,
    CheckpointMetadata,
    CheckpointRequest,
    TensorRequest,
)
from rdma_checkpoint.pyverbs_transport import (
    PyverbsClient,
    PyverbsConnection,
    TransportConfig,
)

logger = logging.getLogger(__name__)


class RDMACheckpointReader(StorageReader):
    """
    PyTorch DCP StorageReader that loads checkpoints over RDMA via pyverbs.

    Uses pyverbs (rdma-core) for RDMA transport.

    Example:
        reader = RDMACheckpointReader("192.0.2.2", 13337)
        state_dict = {"model": model.state_dict()}
        dcp.load(state_dict, storage_reader=reader)
    """

    def __init__(
        self,
        remote_host: str,
        remote_port: int = 13337,
        checkpoint_id: str | None = None,
    ):
        self.remote_host = remote_host
        self.remote_port = remote_port
        self.checkpoint_id = checkpoint_id  # None = latest

        self._client: PyverbsClient | None = None
        self._conn: PyverbsConnection | None = None
        self._loop = None
        self._connected = False
        self._checkpoint_meta: CheckpointMetadata | None = None
        self._dcp_metadata: Metadata | None = None

    def reset(self, checkpoint_id: str | None = None) -> StorageReader:
        """Reset reader for a different checkpoint."""
        self.checkpoint_id = checkpoint_id
        self._checkpoint_meta = None
        self._dcp_metadata = None
        self._connected = False
        return self

    async def _ensure_connected(self) -> None:
        """
        Ensure RDMA connection semantics are established.
        Idempotent - safe to call multiple times.
        """
        if self._connected:
            return

        # Request checkpoint info
        req = CheckpointRequest(checkpoint_id=self.checkpoint_id)
        await self._send_message(MessageType.REQUEST_CHECKPOINT, req.serialize())

        # Receive checkpoint metadata
        msg_type, payload = await self._recv_message()
        if msg_type == MessageType.ERROR:
            raise RuntimeError(f"Server error: {payload.decode()}")
        elif msg_type != MessageType.CHECKPOINT_INFO:
            raise RuntimeError(f"Unexpected message type: {msg_type}")

        self._checkpoint_meta = CheckpointMetadata.deserialize(payload)
        self.checkpoint_id = self._checkpoint_meta.checkpoint_id
        self._connected = True

    def set_up_storage_reader(self, metadata: Metadata, is_coordinator: bool) -> None:
        """Called before load begins."""
        # Only initialize if not already done by read_metadata()
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)

            async def connect():
                config = TransportConfig()
                self._client = PyverbsClient(
                    host=self.remote_host,
                    port=self.remote_port,
                    config=config,
                )
                self._conn = await self._client.connect_async()
                await self._ensure_connected()

            self._loop.run_until_complete(connect())
            logger.info(
                f"Connected to checkpoint server, loading {self.checkpoint_id} "
                f"({self._checkpoint_meta.tensor_count} tensors, "
                f"{self._checkpoint_meta.total_bytes / 1e9:.2f} GB)"
            )

    def read_metadata(self) -> Metadata:
        """Read DCP metadata from server."""
        # Lazy initialization: create loop and connect if needed
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)

            async def connect():
                config = TransportConfig()
                self._client = PyverbsClient(
                    host=self.remote_host,
                    port=self.remote_port,
                    config=config,
                )
                self._conn = await self._client.connect_async()
                await self._ensure_connected()

            self._loop.run_until_complete(connect())
            logger.info(
                f"Connected to checkpoint server, loading {self.checkpoint_id} "
                f"({self._checkpoint_meta.tensor_count} tensors, "
                f"{self._checkpoint_meta.total_bytes / 1e9:.2f} GB)"
            )

        async def _read_metadata():
            await self._send_message(MessageType.REQUEST_METADATA, b"")

            msg_type, payload = await self._recv_message()
            if msg_type != MessageType.METADATA_RESPONSE:
                raise RuntimeError(f"Unexpected message type: {msg_type}")

            # Deserialize via torch.load
            buf = io.BytesIO(payload)
            return torch.load(buf, weights_only=False)

        self._dcp_metadata = self._loop.run_until_complete(_read_metadata())
        return self._dcp_metadata

    def prepare_local_plan(self, plan: LoadPlan) -> LoadPlan:
        """Prepare local load plan."""
        return plan

    def prepare_global_plan(self, plans: list[LoadPlan]) -> list[LoadPlan]:
        """Prepare global load plan."""
        return plans

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        """Read checkpoint data over RDMA."""
        fut = Future()

        async def _read():
            for read_item in plan.items:
                fqn = str(read_item.storage_index.fqn)

                # Request data (could be tensor or bytes)
                req = TensorRequest(
                    checkpoint_id=self.checkpoint_id,
                    fqn=fqn,
                )
                await self._send_message(MessageType.REQUEST_TENSOR, req.serialize())

                # Receive header to determine type
                msg_type, payload = await self._recv_message()
                if msg_type == MessageType.ERROR:
                    raise RuntimeError(f"Server error: {payload.decode()}")

                if msg_type == MessageType.TENSOR_RESPONSE:
                    # TENSOR PATH
                    header = TensorHeader.deserialize(payload)

                    tensor_buf = bytearray(header.byte_size)
                    await self._conn.recv(tensor_buf)

                    dtype = getattr(torch, header.dtype.split(".")[-1])
                    tensor = torch.frombuffer(tensor_buf, dtype=dtype).reshape(header.shape)

                    target_tensor = planner.resolve_tensor(read_item)
                    target_tensor.copy_(tensor)
                    planner.commit_tensor(read_item, target_tensor)

                elif msg_type == MessageType.BYTES_RESPONSE:
                    # BYTES PATH (non-tensor: param_groups, scalars, etc.)
                    header = BytesHeader.deserialize(payload)

                    bytes_buf = bytearray(header.byte_size)
                    await self._conn.recv(bytes_buf)

                    # Wrap in BytesIO and pass to planner
                    buf = io.BytesIO(bytes(bytes_buf))
                    buf.seek(0)  # Important: seek to beginning
                    planner.load_bytes(read_item, buf)  # Planner handles deserialization

                else:
                    raise RuntimeError(f"Unexpected message type: {msg_type}")

        try:
            self._loop.run_until_complete(_read())
            fut.set_result(None)
        except Exception as e:
            fut.set_exception(e)

        return fut

    def finish(self) -> None:
        """Cleanup after load."""
        async def _finish():
            if self._conn:
                await self._conn.close()
                self._conn = None
            if self._client:
                self._client.close()
                self._client = None

        if self._loop:
            self._loop.run_until_complete(_finish())

            # Cancel pending tasks gracefully to avoid "Task was destroyed but pending" error
            pending = asyncio.all_tasks(self._loop)
            for task in pending:
                task.cancel()

            # Wait for cancellations to complete
            if pending:
                self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

            # Close loop
            self._loop.close()
            self._loop = None

        logger.info(f"Finished loading checkpoint {self.checkpoint_id}")

    async def _send_message(self, msg_type: MessageType, payload: bytes) -> None:
        """Send a protocol message over TCP control channel."""
        await self._conn.send_control_message(msg_type, payload)

    async def _recv_message(self) -> tuple[MessageType, bytes]:
        """Receive a protocol message over TCP control channel."""
        return await self._conn.recv_control_message()

    @classmethod
    def validate_checkpoint_id(cls, checkpoint_id: Union[str, PathLike]) -> bool:
        """
        Validate if checkpoint_id is supported by RDMA storage.

        RDMA checkpoints use string identifiers (not file paths) that are
        sent to remote servers. Valid checkpoint IDs are non-empty strings.

        Args:
            checkpoint_id: String identifier or path-like object

        Returns:
            True if checkpoint_id is a valid non-empty string, False otherwise
        """
        # Reject PathLike objects (file paths not applicable for RDMA)
        if isinstance(checkpoint_id, PathLike):
            return False

        # Accept non-empty strings
        if isinstance(checkpoint_id, str) and len(checkpoint_id) > 0:
            return True

        return False
