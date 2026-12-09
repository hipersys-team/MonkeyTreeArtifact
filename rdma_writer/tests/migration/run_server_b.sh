#!/bin/bash
# Server B: Rank 1 (staying worker)
# This script starts training on Server B as rank 1 in a 2-node setup.
# Server B will stay running and continue training after A migrates to C.

set -e

# Configuration
export MASTER_ADDR="${MASTER_ADDR:-localhost}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export NODE_RANK=1
export WORLD_SIZE=2

# Migration coordination ports
export B_HOST="${B_HOST:-localhost}"
export RENDEZVOUS_PORT="${RENDEZVOUS_PORT:-29501}"
export NCCL_PORT="${NCCL_PORT:-29600}"

echo "==================================================================="
echo "Starting Server B (Rank 1 - Staying Worker)"
echo "==================================================================="
echo "MASTER_ADDR: $MASTER_ADDR"
echo "MASTER_PORT: $MASTER_PORT"
echo "NODE_RANK: $NODE_RANK"
echo "WORLD_SIZE: $WORLD_SIZE"
echo "B_HOST (Rendezvous): $B_HOST"
echo "RENDEZVOUS_PORT: $RENDEZVOUS_PORT"
echo "NCCL_PORT: $NCCL_PORT"
echo "==================================================================="
echo ""

# Navigate to project root
cd "$(dirname "$0")/../.."

# Run training using torchrun
torchrun \
    --nnodes=2 \
    --nproc_per_node=1 \
    --rdzv_id=migration_test \
    --rdzv_backend=c10d \
    --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    --node_rank=${NODE_RANK} \
    examples/fsdp_live_migration.py \
    --mode train \
    --rendezvous-host "${B_HOST}" \
    --rendezvous-port ${RENDEZVOUS_PORT} \
    --nccl-init-method "tcp://${B_HOST}:${NCCL_PORT}"
