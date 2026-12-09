"""Protocol definitions for RDMA checkpoint communication."""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any
import pickle
import struct


# --- Struct-based serialization helpers ---

def _encode_string(s: str) -> bytes:
    """Encode a string with length prefix."""
    encoded = s.encode('utf-8')
    return struct.pack('!H', len(encoded)) + encoded


def _decode_string(data: bytes, offset: int) -> tuple[str, int]:
    """Decode a length-prefixed string, returning (string, new_offset)."""
    length = struct.unpack_from('!H', data, offset)[0]
    offset += 2
    return data[offset:offset+length].decode('utf-8'), offset + length


def _encode_shape(shape: tuple) -> bytes:
    """Encode a shape tuple with dimension count prefix."""
    dims = len(shape)
    return struct.pack(f'!B{dims}Q', dims, *shape)


def _decode_shape(data: bytes, offset: int) -> tuple[tuple, int]:
    """Decode a shape tuple, returning (shape, new_offset)."""
    dims = data[offset]
    offset += 1
    shape = struct.unpack_from(f'!{dims}Q', data, offset)
    return shape, offset + dims * 8


# Header format: message_type (1 byte) + payload_length (8 bytes)
HEADER_FORMAT = "!BQ"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

# Maximum control message size (64KB) - for combined header+payload recv buffers
MAX_CONTROL_MSG_SIZE = 64 * 1024


class MessageType(IntEnum):
    """Message types for checkpoint protocol."""

    # Client -> Server
    BEGIN_CHECKPOINT = 1      # Start a new checkpoint
    TENSOR_HEADER = 2         # Metadata for incoming tensor
    TENSOR_DATA = 3           # Raw tensor bytes
    METADATA = 4              # DCP metadata
    END_CHECKPOINT = 5        # Finalize checkpoint
    BYTES_HEADER = 6          # Metadata for incoming non-tensor bytes

    # Client -> Server (read)
    REQUEST_CHECKPOINT = 10   # Request to read a checkpoint
    REQUEST_TENSOR = 11       # Request specific tensor
    REQUEST_METADATA = 12     # Request checkpoint metadata

    # Server -> Client
    ACK = 20                  # Acknowledgment
    CHECKPOINT_INFO = 21      # Checkpoint metadata response
    TENSOR_RESPONSE = 22      # Tensor data response
    METADATA_RESPONSE = 23    # DCP metadata response
    BYTES_RESPONSE = 24       # Bytes data response (for non-tensor)
    ERROR = 30                # Error response

    # Phase 2: Checkpoint groups (multi-rank/FSDP)
    BEGIN_CHECKPOINT_GROUP = 40   # Start a grouped checkpoint
    CHECKPOINT_SHARD = 41         # Individual shard within group
    END_CHECKPOINT_GROUP = 42     # Finalize group
    GROUP_STATUS = 43             # Query group completion status

    # One-sided RDMA Write protocol
    MR_INFO = 50                  # Server -> Client: MR details for RDMA Write
    TRANSFER_COMPLETE = 51        # Client -> Server: bulk transfer done
    BATCH_COMPLETE = 52           # Client -> Server: batch written, ready to process
    BATCH_ACK = 53                # Server -> Client: batch processed, buffer ready


@dataclass
class TensorHeader:
    """Metadata describing a tensor being transferred."""

    fqn: str                  # Fully qualified name (e.g., "model.layer1.weight")
    shape: tuple
    dtype: str                # String repr of torch dtype
    numel: int
    byte_size: int
    index: int                # Index in checkpoint

    def serialize(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "TensorHeader":
        return pickle.loads(data)


@dataclass
class BytesHeader:
    """Metadata describing bytes data being transferred (non-tensor data)."""

    fqn: str                  # Fully qualified name
    byte_size: int            # Size of data in bytes
    index: int                # Index in checkpoint

    def serialize(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "BytesHeader":
        return pickle.loads(data)


@dataclass
class RDMAStorageInfo:
    """Storage metadata for tensors persisted via RDMA."""

    fqn: str                   # Fully qualified name of the tensor
    index: int                 # Index in checkpoint
    byte_size: int             # Size of tensor data in bytes
    checkpoint_id: str = ""    # Checkpoint this tensor belongs to

    def serialize(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "RDMAStorageInfo":
        return pickle.loads(data)


@dataclass
class CheckpointMetadata:
    """Metadata for a complete checkpoint."""
    
    checkpoint_id: str
    timestamp: float
    tensor_count: int
    total_bytes: int
    tensor_headers: list[TensorHeader] = field(default_factory=list)
    dcp_metadata: Any = None  # PyTorch DCP Metadata object
    
    def serialize(self) -> bytes:
        return pickle.dumps(self)
    
    @classmethod
    def deserialize(cls, data: bytes) -> "CheckpointMetadata":
        return pickle.loads(data)


@dataclass
class CheckpointRequest:
    """Request to read a checkpoint."""
    
    checkpoint_id: str | None = None  # None = latest
    
    def serialize(self) -> bytes:
        return pickle.dumps(self)
    
    @classmethod
    def deserialize(cls, data: bytes) -> "CheckpointRequest":
        return pickle.loads(data)


@dataclass
class TensorRequest:
    """Request for a specific tensor."""
    
    checkpoint_id: str
    fqn: str                  # Fully qualified name
    index: int | None = None  # Alternative: by index
    
    def serialize(self) -> bytes:
        return pickle.dumps(self)
    
    @classmethod
    def deserialize(cls, data: bytes) -> "TensorRequest":
        return pickle.loads(data)


@dataclass
class CheckpointGroupMetadata:
    """
    Metadata for a checkpoint group (multi-rank/FSDP).

    Phase 2: Used for coordinating checkpoints from multiple workers.
    """

    group_id: str
    total_ranks: int
    expected_shards: int  # May differ from ranks for FSDP
    checkpoint_id: str    # Base checkpoint ID for the group
    timestamp: float

    # Tracking (server-side)
    received_shards: set[int] = field(default_factory=set)
    shard_metadata: dict[int, CheckpointMetadata] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        """Check if all expected shards have been received."""
        return len(self.received_shards) == self.expected_shards

    def serialize(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "CheckpointGroupMetadata":
        return pickle.loads(data)


@dataclass
class ShardInfo:
    """
    Info about a single shard within a checkpoint group.

    Phase 2: Sent by each rank when contributing to a group checkpoint.
    """

    rank: int
    shard_index: int
    total_shards: int
    group_id: str

    def serialize(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "ShardInfo":
        return pickle.loads(data)


# MR Info format for one-sided RDMA Write
MR_INFO_FORMAT = "!QIQ"  # addr (8B) + rkey (4B) + size (8B)
MR_INFO_SIZE = struct.calcsize(MR_INFO_FORMAT)

# Double-buffer MR Info format: two buffers for ping-pong
MR_INFO_DOUBLE_FORMAT = "!QIQIQ"  # addr_a (8B) + rkey_a (4B) + addr_b (8B) + rkey_b (4B) + size (8B)
MR_INFO_DOUBLE_SIZE = struct.calcsize(MR_INFO_DOUBLE_FORMAT)

# Manifest header reserved size (64KB for manifest at offset 0)
MANIFEST_RESERVED_SIZE = 65536


@dataclass
class MRInfo:
    """Memory region info for RDMA Write operations."""

    addr: int   # Remote memory address
    rkey: int   # Remote key for RDMA access
    size: int   # Size of the memory region

    def serialize(self) -> bytes:
        return struct.pack(MR_INFO_FORMAT, self.addr, self.rkey, self.size)

    @classmethod
    def deserialize(cls, data: bytes) -> "MRInfo":
        addr, rkey, size = struct.unpack(MR_INFO_FORMAT, data)
        return cls(addr, rkey, size)


@dataclass
class MRInfoDouble:
    """Memory region info for double-buffered RDMA Write operations.

    Contains two buffers (A and B) for ping-pong operation. Client writes
    to one buffer while server processes the other, maximizing throughput.
    """

    addr_a: int   # Remote memory address for buffer A
    rkey_a: int   # Remote key for buffer A
    addr_b: int   # Remote memory address for buffer B
    rkey_b: int   # Remote key for buffer B
    size: int     # Size of each buffer (both are same size)

    def serialize(self) -> bytes:
        return struct.pack(
            MR_INFO_DOUBLE_FORMAT,
            self.addr_a, self.rkey_a,
            self.addr_b, self.rkey_b,
            self.size
        )

    @classmethod
    def deserialize(cls, data: bytes) -> "MRInfoDouble":
        addr_a, rkey_a, addr_b, rkey_b, size = struct.unpack(MR_INFO_DOUBLE_FORMAT, data)
        return cls(addr_a, rkey_a, addr_b, rkey_b, size)


# ManifestEntry struct format: offset(Q) + size(Q) + is_tensor(B) + numel(Q) +
#                              index(i) + chunk_index(i) + total_chunks(i) + total_size(Q)
MANIFEST_ENTRY_FIXED_FORMAT = "!QQBQiiiQ"  # 49 bytes
MANIFEST_ENTRY_FIXED_SIZE = struct.calcsize(MANIFEST_ENTRY_FIXED_FORMAT)


@dataclass
class ManifestEntry:
    """Entry in the transfer manifest describing a data chunk."""

    fqn: str           # Fully qualified name
    offset: int        # Offset in server buffer
    size: int          # Size of data in bytes (this chunk)
    is_tensor: bool    # True for tensor, False for bytes
    shape: tuple = ()  # Tensor shape (only for tensors, first chunk only)
    dtype: str = ""    # Tensor dtype (only for tensors, first chunk only)
    numel: int = 0     # Number of elements (only for tensors, first chunk only)
    index: int = 0     # Index in checkpoint

    # Chunking support for items larger than buffer
    chunk_index: int = 0      # 0-based index (0 = first/only chunk)
    total_chunks: int = 1     # Total chunks for this item (1 = no splitting)
    total_size: int = 0       # Total item size in bytes (all chunks combined)

    def serialize(self) -> bytes:
        """Serialize to bytes using struct packing."""
        fqn_bytes = self.fqn.encode('utf-8')
        dtype_bytes = self.dtype.encode('utf-8')
        shape_bytes = _encode_shape(self.shape)

        fixed = struct.pack(
            MANIFEST_ENTRY_FIXED_FORMAT,
            self.offset, self.size, self.is_tensor, self.numel,
            self.index, self.chunk_index, self.total_chunks, self.total_size
        )
        return (fixed +
                struct.pack('!HH', len(fqn_bytes), len(dtype_bytes)) +
                fqn_bytes + dtype_bytes + shape_bytes)

    @classmethod
    def deserialize(cls, data: bytes, offset: int = 0) -> tuple["ManifestEntry", int]:
        """Deserialize from bytes, returning (entry, new_offset)."""
        (entry_offset, size, is_tensor, numel, index,
         chunk_index, total_chunks, total_size) = struct.unpack_from(
            MANIFEST_ENTRY_FIXED_FORMAT, data, offset
        )
        offset += MANIFEST_ENTRY_FIXED_SIZE

        fqn_len, dtype_len = struct.unpack_from('!HH', data, offset)
        offset += 4

        fqn = data[offset:offset+fqn_len].decode('utf-8')
        offset += fqn_len
        dtype = data[offset:offset+dtype_len].decode('utf-8')
        offset += dtype_len

        shape, offset = _decode_shape(data, offset)

        return cls(
            fqn=fqn, offset=entry_offset, size=size, is_tensor=bool(is_tensor),
            shape=shape, dtype=dtype, numel=numel, index=index,
            chunk_index=chunk_index, total_chunks=total_chunks, total_size=total_size
        ), offset


@dataclass
class TransferManifest:
    """Manifest describing all data written via RDMA Write."""

    checkpoint_id: str
    total_size: int
    entries: list[ManifestEntry] = field(default_factory=list)

    def serialize(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "TransferManifest":
        return pickle.loads(data)


@dataclass
class TransferComplete:
    """Signal that bulk RDMA Write transfer is complete."""

    checkpoint_id: str
    total_bytes: int
    manifest_size: int

    def serialize(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def deserialize(cls, data: bytes) -> "TransferComplete":
        return pickle.loads(data)


# BatchManifest header format: batch_index(i) + batch_size(Q) + is_final(B) +
#                              buffer_index(B) + checkpoint_id_len(H) + entry_count(I)
BATCH_MANIFEST_HEADER_FORMAT = "!iQBBHI"  # 20 bytes
BATCH_MANIFEST_HEADER_SIZE = struct.calcsize(BATCH_MANIFEST_HEADER_FORMAT)


@dataclass
class BatchManifest:
    """Manifest describing a batch of data written via RDMA Write."""

    checkpoint_id: str
    batch_index: int
    batch_size: int
    entries: list[ManifestEntry]
    is_final: bool = False
    buffer_index: int = 0  # Which buffer this batch uses (0=A, 1=B) for double-buffering

    def serialize(self) -> bytes:
        """Serialize to bytes using struct packing."""
        checkpoint_id_bytes = self.checkpoint_id.encode('utf-8')
        header = struct.pack(
            BATCH_MANIFEST_HEADER_FORMAT,
            self.batch_index, self.batch_size, self.is_final,
            self.buffer_index, len(checkpoint_id_bytes), len(self.entries)
        )
        entry_data = b''.join(e.serialize() for e in self.entries)
        return header + checkpoint_id_bytes + entry_data

    @classmethod
    def deserialize(cls, data: bytes) -> "BatchManifest":
        """Deserialize from bytes."""
        offset = 0
        (batch_index, batch_size, is_final, buffer_index,
         ckpt_id_len, entry_count) = struct.unpack_from(BATCH_MANIFEST_HEADER_FORMAT, data, offset)
        offset += BATCH_MANIFEST_HEADER_SIZE

        checkpoint_id = data[offset:offset+ckpt_id_len].decode('utf-8')
        offset += ckpt_id_len

        entries = []
        for _ in range(entry_count):
            entry, offset = ManifestEntry.deserialize(data, offset)
            entries.append(entry)

        return cls(
            checkpoint_id=checkpoint_id, batch_index=batch_index,
            batch_size=batch_size, entries=entries,
            is_final=bool(is_final), buffer_index=buffer_index,
        )


def pack_message(msg_type: MessageType, payload: bytes) -> tuple[bytes, bytes]:
    """Pack a message with header. Returns (header, payload) for separate sends."""
    header = struct.pack(HEADER_FORMAT, msg_type, len(payload))
    return header, payload


def unpack_header(header_bytes: bytes) -> tuple[MessageType, int]:
    """Unpack header to get message type and payload length."""
    msg_type, length = struct.unpack(HEADER_FORMAT, header_bytes)
    return MessageType(msg_type), length
