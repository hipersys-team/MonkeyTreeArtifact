#!/bin/bash
# Run Worker B (rank 1) - The worker that stays and reforms with C
#
# Machine: $WORKER_B_IP
# Role: Trains with A, waits for C after A migrates, continues training
#
# Usage:
#   ./tests/distributed/run_worker_b.sh

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

# ============================================================================
# Network Configuration
# ============================================================================
WORKER_A_IP="${WORKER_A_IP:?set WORKER_A_IP in testbed.env or the environment}"    # Rank 0 (master, initial)
WORKER_B_IP="${WORKER_B_IP:?set WORKER_B_IP in testbed.env or the environment}"    # This machine (rank 1, becomes rank 0 after migration)
WORKER_C_IP="${WORKER_C_IP:?set WORKER_C_IP in testbed.env or the environment}"    # Migration destination

MASTER_ADDR="$WORKER_A_IP"    # Rank 0 is master for NCCL (initial)
MASTER_PORT=29500
NEW_MASTER_ADDR="$WORKER_B_IP"  # This machine becomes master after migration
NEW_MASTER_PORT=29502
CHECKPOINT_PORT=13337
RENDEZVOUS_PORT=29501         # TCPStore for migration coordination

# ============================================================================
# Model Configuration
# ============================================================================
HIDDEN_SIZE=${HIDDEN_SIZE:-4096}   # ~300MB model
BATCH_SIZE=${BATCH_SIZE:-32}
EPOCHS=1000

echo "======================================================================"
echo "Worker B (Rank 1) - Stays and Reforms"
echo "======================================================================"
echo ""
echo "Network:"
echo "  Worker A:     $WORKER_A_IP (rank 0, master)"
echo "  This machine: $WORKER_B_IP (rank 1)"
echo "  Worker C:     $WORKER_C_IP (migration destination)"
echo ""
echo "Model:"
echo "  Hidden size: $HIDDEN_SIZE"
echo "  Batch size:  $BATCH_SIZE"
echo ""
echo "Ports:"
echo "  NCCL master: $MASTER_PORT"
echo "  Checkpoint:  $CHECKPOINT_PORT"
echo "  Rendezvous:  $RENDEZVOUS_PORT"
echo ""
echo "======================================================================"
echo ""
echo "INSTRUCTIONS:"
echo "  1. Start this script (Worker B) FIRST"
echo ""
echo "  2. Then start Worker A on $WORKER_A_IP:"
echo "     ./tests/distributed/run_worker_a.sh"
echo ""
echo "  3. Once training starts, start Worker C on $WORKER_C_IP:"
echo "     ./tests/distributed/run_worker_c.sh"
echo ""
echo "  4. Trigger migration from any machine:"
echo "     ./tests/distributed/trigger_migration.sh"
echo ""
echo "======================================================================"
echo ""
read -p "Press Enter to start Worker B..."

cd "$PROJECT_DIR"

# Set environment
export MASTER_ADDR="$MASTER_ADDR"
export MASTER_PORT="$MASTER_PORT"
export WORLD_SIZE=2
export RANK=1
export LOCAL_RANK=0   # Local rank is 0 since this is the only process on this node

echo ""
echo "Starting training as rank 1..."
echo "Waiting for rank 0 to connect..."
echo ""

/usr/bin/python3 examples/ddp_live_migration.py \
    --mode train \
    --hidden-size $HIDDEN_SIZE \
    --batch-size $BATCH_SIZE \
    --epochs $EPOCHS \
    --rendezvous-host "$WORKER_A_IP" \
    --rendezvous-port $RENDEZVOUS_PORT \
    --nccl-init-method "tcp://${MASTER_ADDR}:${MASTER_PORT}" \
    --new-nccl-init-method "tcp://${NEW_MASTER_ADDR}:${NEW_MASTER_PORT}"
