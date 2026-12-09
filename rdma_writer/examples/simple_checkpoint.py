#!/usr/bin/env python3
"""
Example: RDMA checkpointing with a simple model.

Usage:
    # Terminal 1: Start server
    python -m rdma_checkpoint.server --port 13337
    
    # Terminal 2: Run this example
    python examples/simple_checkpoint.py --remote-host localhost
"""

import argparse
import torch
import torch.nn as nn
import torch.distributed.checkpoint as dcp
from rdma_checkpoint import RDMACheckpointWriter, RDMACheckpointReader


class SimpleModel(nn.Module):
    """A simple model for testing."""
    
    def __init__(self, hidden_size: int = 1024):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.ReLU(),
            nn.Linear(hidden_size * 4, hidden_size * 4),
            nn.ReLU(),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        
    def forward(self, x):
        return self.layers(x)


def save_checkpoint(model, optimizer, remote_host: str, remote_port: int):
    """Save model checkpoint over RDMA."""
    state_dict = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    
    writer = RDMACheckpointWriter(
        remote_host=remote_host,
        remote_port=remote_port,
    )
    
    print(f"Saving checkpoint to {remote_host}:{remote_port}...")
    dcp.save(state_dict, storage_writer=writer)
    print(f"Checkpoint saved: {writer.checkpoint_id}")
    
    return writer.checkpoint_id


def load_checkpoint(model, optimizer, remote_host: str, remote_port: int, checkpoint_id: str = None):
    """Load model checkpoint over RDMA."""
    state_dict = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    
    reader = RDMACheckpointReader(
        remote_host=remote_host,
        remote_port=remote_port,
        checkpoint_id=checkpoint_id,
    )
    
    print(f"Loading checkpoint from {remote_host}:{remote_port}...")
    dcp.load(state_dict, storage_reader=reader)
    print(f"Checkpoint loaded: {reader.checkpoint_id}")
    
    # Update model and optimizer
    model.load_state_dict(state_dict["model"])
    optimizer.load_state_dict(state_dict["optimizer"])


def main():
    parser = argparse.ArgumentParser(description="RDMA Checkpoint Example")
    parser.add_argument("--remote-host", default="localhost", help="Checkpoint server host")
    parser.add_argument("--remote-port", type=int, default=13337, help="Checkpoint server port")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Model hidden size")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    
    args = parser.parse_args()
    
    # Create model
    print(f"Creating model (hidden_size={args.hidden_size}) on {args.device}")
    model = SimpleModel(hidden_size=args.hidden_size).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    # Print model size
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(f"Model size: {param_bytes / 1e6:.2f} MB")
    
    # Simulate some training
    print("Simulating training step...")
    x = torch.randn(32, args.hidden_size, device=args.device)
    loss = model(x).sum()
    loss.backward()
    optimizer.step()
    
    # Save checkpoint
    ckpt_id = save_checkpoint(model, optimizer, args.remote_host, args.remote_port)
    
    # Create fresh model and load checkpoint
    print("\nCreating fresh model and loading checkpoint...")
    model2 = SimpleModel(hidden_size=args.hidden_size).to(args.device)
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    
    load_checkpoint(model2, optimizer2, args.remote_host, args.remote_port, ckpt_id)
    
    # Verify
    print("\nVerifying checkpoint...")
    for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
        if not torch.allclose(p1, p2):
            print(f"  MISMATCH: {n1}")
        else:
            print(f"  OK: {n1}")
            
    print("\nDone!")


if __name__ == "__main__":
    main()
