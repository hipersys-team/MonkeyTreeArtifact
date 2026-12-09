#!/bin/bash
# Worker E - REPLACEMENT (joins after A migrates)
# Machine: $WORKER_E_IP

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MIGRATION_DIR="$(dirname "$SCRIPT_DIR")"

# Network Configuration
WORKER_A_IP="${WORKER_A_IP:?set WORKER_A_IP in testbed.env or the environment}"
WORKER_B_IP="${WORKER_B_IP:?set WORKER_B_IP in testbed.env or the environment}"
WORKER_C_IP="${WORKER_C_IP:?set WORKER_C_IP in testbed.env or the environment}"
WORKER_D_IP="${WORKER_D_IP:?set WORKER_D_IP in testbed.env or the environment}"
WORKER_E_IP="${WORKER_E_IP:?set WORKER_E_IP in testbed.env or the environment}"    # This machine

CHECKPOINT_PORT=13337
RENDEZVOUS_PORT=29501
NEW_MASTER_PORT=29502

# Model Configuration (must match training workers)
MODEL_FLAVOR="${MODEL_FLAVOR:-debugmodel}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SEQ_LEN="${SEQ_LEN:-2048}"
MAX_STEPS="${MAX_STEPS:-1000}"
LR="${LR:-8e-4}"
DTYPE="${DTYPE:-float32}"  # Use bfloat16 for 8B+ models

echo "======================================================================"
echo "Worker E - Replacement (Joins After Migration)"
echo "======================================================================"
echo ""
echo "Network:"
echo "  Worker A:     $WORKER_A_IP (rank 0, will migrate)"
echo "  Worker B:     $WORKER_B_IP (rank 1, stays)"
echo "  Worker C:     $WORKER_C_IP (rank 2, stays)"
echo "  Worker D:     $WORKER_D_IP (rank 3, stays)"
echo "  This machine: $WORKER_E_IP (replacement, takes over rank 0)"
echo ""
echo "Ports:"
echo "  Checkpoint server: $CHECKPOINT_PORT"
echo "  Rendezvous:        $RENDEZVOUS_PORT"
echo "  New NCCL master:   $NEW_MASTER_PORT (on this machine after migration)"
echo ""
echo "Model: $MODEL_FLAVOR (dtype: $DTYPE)"
echo "======================================================================"
echo ""
echo "This worker will:"
echo "  1. Start checkpoint server on port $CHECKPOINT_PORT"
echo "  2. Wait for checkpoint from Worker A"
echo "  3. Load checkpoint and signal ready"
echo "  4. Join Workers B, C, D in new process group as rank 0"
echo "  5. Continue training"
echo ""
echo "======================================================================"
echo ""
read -p "Press Enter to start Worker E..."

cd "$MIGRATION_DIR"

echo ""
echo "Starting checkpoint server and waiting for migration..."
echo ""

exec python3 standalone_train.py \
    --mode join \
    --model-flavor "$MODEL_FLAVOR" \
    --dtype "$DTYPE" \
    --batch-size $BATCH_SIZE \
    --seq-len $SEQ_LEN \
    --max-steps $MAX_STEPS \
    --lr $LR \
    --world-size 4 \
    --checkpoint-port $CHECKPOINT_PORT \
    --rendezvous-host "$WORKER_E_IP" \
    --rendezvous-port $RENDEZVOUS_PORT \
    --new-master-port $NEW_MASTER_PORT
