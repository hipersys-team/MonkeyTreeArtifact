#!/bin/bash
# Worker A - Rank 0 - MIGRATES
# Machine: $WORKER_A_IP

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MIGRATION_DIR="$(dirname "$SCRIPT_DIR")"

# Network Configuration
WORKER_A_IP="${WORKER_A_IP:?set WORKER_A_IP in testbed.env or the environment}"    # This machine (rank 0, migrates)
WORKER_B_IP="${WORKER_B_IP:?set WORKER_B_IP in testbed.env or the environment}"    # Rank 1 (stays)
WORKER_C_IP="${WORKER_C_IP:?set WORKER_C_IP in testbed.env or the environment}"    # Rank 2 (stays)
WORKER_D_IP="${WORKER_D_IP:?set WORKER_D_IP in testbed.env or the environment}"    # Rank 3 (stays)
WORKER_E_IP="${WORKER_E_IP:?set WORKER_E_IP in testbed.env or the environment}"    # Replacement (joins)

MASTER_ADDR="$WORKER_A_IP"
MASTER_PORT=29500
RENDEZVOUS_PORT=29501

# Model Configuration
MODEL_FLAVOR="${MODEL_FLAVOR:-debugmodel}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SEQ_LEN="${SEQ_LEN:-2048}"
MAX_STEPS="${MAX_STEPS:-1000}"
DTYPE="${DTYPE:-float32}"  # Use bfloat16 for 8B+ models

echo "======================================================================"
echo "Worker A (Rank 0) - Will Migrate"
echo "======================================================================"
echo ""
echo "Network:"
echo "  This machine: $WORKER_A_IP (rank 0, will migrate)"
echo "  Worker B:     $WORKER_B_IP (rank 1, stays)"
echo "  Worker C:     $WORKER_C_IP (rank 2, stays)"
echo "  Worker D:     $WORKER_D_IP (rank 3, stays)"
echo "  Worker E:     $WORKER_E_IP (replacement)"
echo ""
echo "Model: $MODEL_FLAVOR (dtype: $DTYPE)"
echo "======================================================================"
echo ""
read -p "Press Enter to start Worker A..."

cd "$MIGRATION_DIR"

echo ""
echo "Starting training as rank 0..."
echo "PID: $$"
echo ""

exec python3 standalone_train.py \
    --mode train \
    --model-flavor "$MODEL_FLAVOR" \
    --dtype "$DTYPE" \
    --batch-size $BATCH_SIZE \
    --seq-len $SEQ_LEN \
    --max-steps $MAX_STEPS \
    --world-size 4 \
    --rank 0 \
    --master-addr "$MASTER_ADDR" \
    --master-port $MASTER_PORT \
    --rendezvous-host "$WORKER_A_IP" \
    --rendezvous-port $RENDEZVOUS_PORT \
    --new-master-port 29502
