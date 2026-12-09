#!/usr/bin/env python3
"""
Data utilities for RDMA checkpoint examples.

This module provides dataset classes for testing checkpointing and migration.
"""

import torch
from torch.utils.data import Dataset


class DummyDataset(Dataset):
    """
    Deterministic dataset for testing migration and checkpointing.

    Generates synthetic data based on index for reproducible testing.
    Each sample is deterministically generated from its index, allowing
    verification that batch ordering is preserved across migration.

    Args:
        size: Total number of samples in dataset
        feature_dim: Dimension of input features

    Example:
        >>> dataset = DummyDataset(size=1000, feature_dim=128)
        >>> x, y = dataset[42]  # Always returns same data for index 42
        >>> x.shape
        torch.Size([128])
    """

    def __init__(self, size: int = 1000, feature_dim: int = 128):
        self.size = size
        self.feature_dim = feature_dim

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Generate deterministic sample based on index.

        Args:
            idx: Sample index

        Returns:
            Tuple of (features, label) where:
                - features: Tensor of shape [feature_dim]
                - label: Scalar tensor with class label (idx % 10)
        """
        # Use index as seed for deterministic generation
        torch.manual_seed(idx)
        x = torch.randn(self.feature_dim)
        y = torch.tensor(idx % 10, dtype=torch.long)  # 10 classes
        return x, y
