#!/usr/bin/env python
"""Setup script for rdma-checkpoint."""
from setuptools import setup, find_packages

setup(
    name="rdma-checkpoint",
    version="0.1.0",
    description="Zero-copy RDMA checkpointing for PyTorch DCP",
    author="Frank",
    python_requires=">=3.9",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.20.0",
    ],
    entry_points={
        "console_scripts": [
            "rdma-ckpt-server=rdma_checkpoint.server:main",
        ],
    },
)
