#!/bin/bash
# Server C: Replacement worker (waits for checkpoint)
# This script starts Server C in "join" mode, waiting to receive a checkpoint
# from Server A via RDMA and then join the training with Server B.

set -e

# Configuration
export CHECKPOINT_PORT="${CHECKPOINT_PORT:-13337}"
export B_HOST="${B_HOST:-localhost}"
export RENDEZVOUS_PORT="${RENDEZVOUS_PORT:-29501}"
export NCCL_PORT="${NCCL_PORT:-29600}"

echo "==================================================================="
echo "Starting Server C (Replacement Worker)"
echo "==================================================================="
echo "CHECKPOINT_PORT: $CHECKPOINT_PORT"
echo "B_HOST (Rendezvous): $B_HOST"
echo "RENDEZVOUS_PORT: $RENDEZVOUS_PORT"
echo "NCCL_PORT: $NCCL_PORT"
echo "==================================================================="
echo ""
echo "Waiting for checkpoint from migrating worker..."
echo ""

# Navigate to project root
cd "$(dirname "$0")/../.."

# Run in join mode - wait for checkpoint and join training
python examples/fsdp_live_migration.py \
    --mode join \
    --checkpoint-port ${CHECKPOINT_PORT} \
    --rendezvous-host "${B_HOST}" \
    --rendezvous-port ${RENDEZVOUS_PORT} \
    --nccl-init-method "tcp://${B_HOST}:${NCCL_PORT}"
