"""Pytest configuration and fixtures."""

import pytest


@pytest.fixture
def sample_tensor_header():
    """Create a sample TensorHeader for testing."""
    from rdma_checkpoint.protocol import TensorHeader
    
    return TensorHeader(
        fqn="model.layer1.weight",
        shape=(512, 1024),
        dtype="torch.float32",
        numel=512 * 1024,
        byte_size=512 * 1024 * 4,
        index=0,
    )


@pytest.fixture
def sample_checkpoint_metadata():
    """Create a sample CheckpointMetadata for testing."""
    from rdma_checkpoint.protocol import CheckpointMetadata
    
    return CheckpointMetadata(
        checkpoint_id="test_ckpt",
        timestamp=1234567890.0,
        tensor_count=5,
        total_bytes=1024 * 1024 * 10,
    )
