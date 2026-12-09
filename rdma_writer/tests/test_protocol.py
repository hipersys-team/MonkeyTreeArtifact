"""Tests for RDMA checkpoint protocol."""

import pytest
from rdma_checkpoint.protocol import (
    MessageType,
    TensorHeader,
    CheckpointMetadata,
    CheckpointRequest,
    TensorRequest,
    MRInfo,
    MRInfoDouble,
    BatchManifest,
    ManifestEntry,
    pack_message,
    unpack_header,
    HEADER_SIZE,
)


class TestProtocol:
    """Test protocol serialization/deserialization."""
    
    def test_header_pack_unpack(self):
        """Test message header packing and unpacking."""
        payload = b"test payload"
        header, _ = pack_message(MessageType.ACK, payload)
        
        assert len(header) == HEADER_SIZE
        msg_type, length = unpack_header(header)
        
        assert msg_type == MessageType.ACK
        assert length == len(payload)
        
    def test_tensor_header_serialize(self):
        """Test TensorHeader serialization."""
        header = TensorHeader(
            fqn="model.layer1.weight",
            shape=(512, 1024),
            dtype="torch.float32",
            numel=512 * 1024,
            byte_size=512 * 1024 * 4,
            index=0,
        )
        
        data = header.serialize()
        restored = TensorHeader.deserialize(data)
        
        assert restored.fqn == header.fqn
        assert restored.shape == header.shape
        assert restored.dtype == header.dtype
        assert restored.numel == header.numel
        assert restored.byte_size == header.byte_size
        
    def test_checkpoint_metadata_serialize(self):
        """Test CheckpointMetadata serialization."""
        meta = CheckpointMetadata(
            checkpoint_id="ckpt_123",
            timestamp=1234567890.0,
            tensor_count=10,
            total_bytes=1024 * 1024 * 100,
        )
        
        data = meta.serialize()
        restored = CheckpointMetadata.deserialize(data)
        
        assert restored.checkpoint_id == meta.checkpoint_id
        assert restored.timestamp == meta.timestamp
        assert restored.tensor_count == meta.tensor_count
        assert restored.total_bytes == meta.total_bytes
        
    def test_checkpoint_request_serialize(self):
        """Test CheckpointRequest serialization."""
        req = CheckpointRequest(checkpoint_id="ckpt_456")
        
        data = req.serialize()
        restored = CheckpointRequest.deserialize(data)
        
        assert restored.checkpoint_id == req.checkpoint_id
        
    def test_checkpoint_request_latest(self):
        """Test CheckpointRequest with None (latest)."""
        req = CheckpointRequest()
        
        data = req.serialize()
        restored = CheckpointRequest.deserialize(data)
        
        assert restored.checkpoint_id is None
        
    def test_tensor_request_serialize(self):
        """Test TensorRequest serialization."""
        req = TensorRequest(
            checkpoint_id="ckpt_789",
            fqn="model.encoder.weight",
        )
        
        data = req.serialize()
        restored = TensorRequest.deserialize(data)
        
        assert restored.checkpoint_id == req.checkpoint_id
        assert restored.fqn == req.fqn


class TestMRInfo:
    """Test MR info structures for RDMA Write."""

    def test_mr_info_serialize(self):
        """Test MRInfo serialization."""
        mr = MRInfo(addr=0x7f1234567890, rkey=12345, size=16 * 1024 * 1024 * 1024)

        data = mr.serialize()
        restored = MRInfo.deserialize(data)

        assert restored.addr == mr.addr
        assert restored.rkey == mr.rkey
        assert restored.size == mr.size

    def test_mr_info_double_serialize(self):
        """Test MRInfoDouble serialization for double-buffering."""
        mr = MRInfoDouble(
            addr_a=0x7f1234567890,
            rkey_a=12345,
            addr_b=0x7f9876543210,
            rkey_b=54321,
            size=16 * 1024 * 1024 * 1024,
        )

        data = mr.serialize()
        restored = MRInfoDouble.deserialize(data)

        assert restored.addr_a == mr.addr_a
        assert restored.rkey_a == mr.rkey_a
        assert restored.addr_b == mr.addr_b
        assert restored.rkey_b == mr.rkey_b
        assert restored.size == mr.size


class TestBatchManifest:
    """Test BatchManifest with double-buffering support."""

    def test_batch_manifest_serialize(self):
        """Test BatchManifest serialization."""
        entry = ManifestEntry(
            fqn="model.layer.weight",
            offset=65536,
            size=1024 * 1024,
            is_tensor=True,
            shape=(512, 512),
            dtype="torch.float32",
            numel=512 * 512,
            index=0,
        )
        batch = BatchManifest(
            checkpoint_id="ckpt_123",
            batch_index=0,
            batch_size=1024 * 1024,
            entries=[entry],
            is_final=False,
        )

        data = batch.serialize()
        restored = BatchManifest.deserialize(data)

        assert restored.checkpoint_id == batch.checkpoint_id
        assert restored.batch_index == batch.batch_index
        assert restored.batch_size == batch.batch_size
        assert restored.is_final == batch.is_final
        assert restored.buffer_index == 0  # Default value
        assert len(restored.entries) == 1
        assert restored.entries[0].fqn == entry.fqn

    def test_batch_manifest_buffer_index(self):
        """Test BatchManifest with buffer_index for double-buffering."""
        batch = BatchManifest(
            checkpoint_id="ckpt_456",
            batch_index=1,
            batch_size=2048,
            entries=[],
            is_final=True,
            buffer_index=1,  # Using buffer B
        )

        data = batch.serialize()
        restored = BatchManifest.deserialize(data)

        assert restored.buffer_index == 1
        assert restored.is_final is True


class TestStructSerialization:
    """Test struct-based serialization for ManifestEntry and BatchManifest."""

    def test_manifest_entry_roundtrip(self):
        """Test ManifestEntry struct serialization round-trip."""
        entry = ManifestEntry(
            fqn="model.layer1.weight",
            offset=65536,
            size=1024 * 1024,
            is_tensor=True,
            shape=(512, 1024),
            dtype="torch.float32",
            numel=512 * 1024,
            index=5,
            chunk_index=0,
            total_chunks=1,
            total_size=1024 * 1024,
        )

        data = entry.serialize()
        restored, offset = ManifestEntry.deserialize(data)

        assert offset == len(data)
        assert restored.fqn == entry.fqn
        assert restored.offset == entry.offset
        assert restored.size == entry.size
        assert restored.is_tensor == entry.is_tensor
        assert restored.shape == entry.shape
        assert restored.dtype == entry.dtype
        assert restored.numel == entry.numel
        assert restored.index == entry.index
        assert restored.chunk_index == entry.chunk_index
        assert restored.total_chunks == entry.total_chunks
        assert restored.total_size == entry.total_size

    def test_manifest_entry_empty_shape(self):
        """Test ManifestEntry with empty shape (non-tensor)."""
        entry = ManifestEntry(
            fqn="metadata.json",
            offset=0,
            size=256,
            is_tensor=False,
            shape=(),
            dtype="",
            numel=0,
            index=0,
        )

        data = entry.serialize()
        restored, _ = ManifestEntry.deserialize(data)

        assert restored.fqn == entry.fqn
        assert restored.is_tensor is False
        assert restored.shape == ()
        assert restored.dtype == ""

    def test_manifest_entry_high_dimensional(self):
        """Test ManifestEntry with high-dimensional shape."""
        entry = ManifestEntry(
            fqn="transformer.attention.qkv",
            offset=1000000,
            size=8 * 1024 * 1024,
            is_tensor=True,
            shape=(8, 12, 64, 64, 32),  # 5D tensor
            dtype="torch.bfloat16",
            numel=8 * 12 * 64 * 64 * 32,
            index=100,
            chunk_index=2,
            total_chunks=4,
            total_size=32 * 1024 * 1024,
        )

        data = entry.serialize()
        restored, _ = ManifestEntry.deserialize(data)

        assert restored.shape == entry.shape
        assert restored.chunk_index == 2
        assert restored.total_chunks == 4

    def test_manifest_entry_unicode_fqn(self):
        """Test ManifestEntry with unicode characters in fqn."""
        entry = ManifestEntry(
            fqn="模型.层1.权重",  # Chinese characters
            offset=0,
            size=1024,
            is_tensor=True,
            shape=(32, 32),
            dtype="torch.float32",
            numel=1024,
            index=0,
        )

        data = entry.serialize()
        restored, _ = ManifestEntry.deserialize(data)

        assert restored.fqn == entry.fqn

    def test_batch_manifest_roundtrip(self):
        """Test BatchManifest struct serialization round-trip."""
        entries = [
            ManifestEntry(
                fqn=f"layer{i}.weight",
                offset=i * 1024,
                size=1024,
                is_tensor=True,
                shape=(32, 32),
                dtype="torch.float32",
                numel=1024,
                index=i,
            )
            for i in range(3)
        ]
        batch = BatchManifest(
            checkpoint_id="ckpt_test_001",
            batch_index=5,
            batch_size=3 * 1024,
            entries=entries,
            is_final=True,
            buffer_index=1,
        )

        data = batch.serialize()
        restored = BatchManifest.deserialize(data)

        assert restored.checkpoint_id == batch.checkpoint_id
        assert restored.batch_index == batch.batch_index
        assert restored.batch_size == batch.batch_size
        assert restored.is_final is True
        assert restored.buffer_index == 1
        assert len(restored.entries) == 3

        for orig, rest in zip(entries, restored.entries):
            assert rest.fqn == orig.fqn
            assert rest.offset == orig.offset
            assert rest.shape == orig.shape

    def test_batch_manifest_empty_entries(self):
        """Test BatchManifest with no entries."""
        batch = BatchManifest(
            checkpoint_id="empty_batch",
            batch_index=0,
            batch_size=0,
            entries=[],
            is_final=False,
            buffer_index=0,
        )

        data = batch.serialize()
        restored = BatchManifest.deserialize(data)

        assert restored.checkpoint_id == "empty_batch"
        assert len(restored.entries) == 0

    def test_batch_manifest_many_entries(self):
        """Test BatchManifest with many entries."""
        entries = [
            ManifestEntry(
                fqn=f"param_{i:04d}",
                offset=i * 4096,
                size=4096,
                is_tensor=True,
                shape=(64, 64),
                dtype="torch.float32",
                numel=4096,
                index=i,
            )
            for i in range(100)
        ]
        batch = BatchManifest(
            checkpoint_id="large_batch",
            batch_index=0,
            batch_size=100 * 4096,
            entries=entries,
            is_final=True,
            buffer_index=0,
        )

        data = batch.serialize()
        restored = BatchManifest.deserialize(data)

        assert len(restored.entries) == 100
        assert restored.entries[50].fqn == "param_0050"
        assert restored.entries[99].index == 99


class TestMessageTypes:
    """Test message type enum."""

    def test_message_types_unique(self):
        """Ensure all message types have unique values."""
        values = [m.value for m in MessageType]
        assert len(values) == len(set(values))

    def test_client_server_ranges(self):
        """Test that client->server and server->client have distinct ranges."""
        client_types = [
            MessageType.BEGIN_CHECKPOINT,
            MessageType.TENSOR_HEADER,
            MessageType.TENSOR_DATA,
            MessageType.METADATA,
            MessageType.END_CHECKPOINT,
            MessageType.REQUEST_CHECKPOINT,
            MessageType.REQUEST_TENSOR,
            MessageType.REQUEST_METADATA,
        ]
        server_types = [
            MessageType.ACK,
            MessageType.CHECKPOINT_INFO,
            MessageType.TENSOR_RESPONSE,
            MessageType.METADATA_RESPONSE,
            MessageType.ERROR,
        ]

        client_values = {m.value for m in client_types}
        server_values = {m.value for m in server_types}

        # No overlap
        assert client_values.isdisjoint(server_values)
