#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Replacement Worker Join Script

This script runs on the replacement worker (E) that will join the training
after another worker migrates out.

Usage:
    python -m torchtitan.experiments.migration.join \
        --config ./train_configs/llama3_migration.toml \
        --checkpoint-port 13337 \
        --rendezvous-host 192.0.2.14 \
        --rendezvous-port 29501 \
        --new-master-addr 192.0.2.15 \
        --new-master-port 29502 \
        --world-size 4
"""

import argparse
import asyncio
import os
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

# Add paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from src.rdma_checkpoint import CheckpointServer
from src.rdma_checkpoint.live_migration import ExternalBarrier


async def join_and_train(args):
    """
    Join training as a replacement worker.

    1. Start checkpoint server
    2. Wait for checkpoint from migrating worker
    3. Load checkpoint
    4. Signal ready to staying workers
    5. Join process group
    6. Continue training
    """
    print(f"\n=== Replacement Worker Join Mode ===")
    print(f"  Checkpoint port: {args.checkpoint_port}")
    print(f"  Will join as rank {args.world_size - 1} after migration")

    # Step 1: Start checkpoint server
    print(f"\n[1/5] Starting checkpoint server...")
    server = CheckpointServer(port=args.checkpoint_port)
    server_task = asyncio.create_task(server.start())

    await asyncio.sleep(0.5)  # Give server time to start
    print(f"  Waiting for checkpoint from migrating worker...")

    # Step 2: Wait for checkpoint
    while len(server._checkpoints) == 0:
        await asyncio.sleep(0.5)

    checkpoint_id = list(server._checkpoints.keys())[0]
    print(f"  Received checkpoint: {checkpoint_id}")

    # Initialize device
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Step 3: Load checkpoint
    print(f"\n[2/5] Loading checkpoint...")
    from torch.distributed import checkpoint as dcp
    from src.rdma_checkpoint.local_reader import LocalCheckpointReader

    reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)

    # We need to create a model that matches the checkpoint
    # Import TorchTitan model
    from torchtitan.models.llama3 import Transformer, llama3_args

    # Get model args for the flavor
    model_args = llama3_args[args.model_flavor]

    # Create model
    model = Transformer(model_args).to(device)

    # Initialize model weights (required before loading checkpoint)
    model.init_weights()

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Step optimizer once to populate state
    dummy_input = torch.randint(0, model_args.vocab_size, (1, 128), device=device)
    output = model(dummy_input)
    loss = output.sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # Prepare checkpoint structure for DCP load
    import numpy as np
    import random
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "training_state": {"step": 0, "epoch": 0, "batch_idx": 0},
        "dataloader": {"sampler_epoch": None},
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }

    # Load checkpoint
    dcp.load(checkpoint, storage_reader=reader)
    print(f"  Checkpoint loaded: step={checkpoint['training_state'].get('step', 0)}")

    # Restore model weights BEFORE DDP
    print(f"  Restoring model weights before DDP...")
    model.load_state_dict(checkpoint["model"])

    # Restore optimizer
    optimizer.load_state_dict(checkpoint["optimizer"])

    # Step 4: Signal ready to staying workers
    print(f"\n[3/5] Signaling ready to staying workers...")
    new_rank = args.world_size - 1  # E joins as last rank

    barrier = ExternalBarrier(
        host=args.rendezvous_host,
        port=args.rendezvous_port,
        world_size=args.world_size,
        rank=new_rank,
        is_master=True,
    )
    barrier.barrier("new_worker_ready", timeout=120.0)
    print(f"  All workers ready at barrier")

    # Step 5: Initialize process group
    print(f"\n[4/5] Initializing process group...")
    init_method = f"tcp://{args.new_master_addr}:{args.new_master_port}"
    print(f"  init_method: {init_method}")

    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=args.world_size,
        rank=new_rank,
    )
    print(f"  Process group initialized as rank {new_rank}")

    # Wrap with DDP
    ddp_model = DDP(model)

    # Restore RNG state
    if "rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["rng_state"]["torch"])
        if checkpoint["rng_state"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["rng_state"]["cuda"])
        np.random.set_state(checkpoint["rng_state"]["numpy"])
        random.setstate(checkpoint["rng_state"]["python"])

    # Stop checkpoint server
    await server.stop()
    server_task.cancel()
    try:
        await server_task
    except asyncio.CancelledError:
        pass

    # Step 6: Continue training
    print(f"\n[5/5] Continuing training...")
    training_state = checkpoint["training_state"]
    step = training_state.get("step", 0)

    # Simple training loop (for demonstration)
    # In production, this would integrate with TorchTitan's full training loop
    print(f"\n[Rank {new_rank}] Starting training from step {step}...")

    for i in range(100):  # Run for 100 more steps
        step += 1

        # Generate random input (for demo - real training would use dataloader)
        input_ids = torch.randint(0, model_args.vocab_size, (args.batch_size, args.seq_len), device=device)

        optimizer.zero_grad()
        output = ddp_model(input_ids)
        loss = output.mean()
        loss.backward()
        optimizer.step()

        if step % 10 == 0:
            print(f"  [Rank {new_rank}] Step {step}, Loss: {loss.item():.6f}")

    print(f"\n[Rank {new_rank}] Training completed")

    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description="Replacement worker join script")
    parser.add_argument("--checkpoint-port", type=int, default=13337)
    parser.add_argument("--rendezvous-host", type=str, required=True,
                        help="This worker's IP for barrier coordination")
    parser.add_argument("--rendezvous-port", type=int, default=29501)
    parser.add_argument("--new-master-addr", type=str, required=True,
                        help="New NCCL master address (usually staying worker B)")
    parser.add_argument("--new-master-port", type=int, default=29502)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--model-flavor", type=str, default="debugmodel",
                        help="Model flavor: debugmodel, 8B, etc.")
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=2048)

    args = parser.parse_args()

    asyncio.run(join_and_train(args))


if __name__ == "__main__":
    main()
