#!/bin/bash
# Worker D - Rank 3 - STAYS (keeps rank 3 after migration)
# Machine: $WORKER_D_IP

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MIGRATION_DIR="$(dirname "$SCRIPT_DIR")"

# Network Configuration
WORKER_A_IP="${WORKER_A_IP:?set WORKER_A_IP in testbed.env or the environment}"
WORKER_B_IP="${WORKER_B_IP:?set WORKER_B_IP in testbed.env or the environment}"
WORKER_C_IP="${WORKER_C_IP:?set WORKER_C_IP in testbed.env or the environment}"
WORKER_D_IP="${WORKER_D_IP:?set WORKER_D_IP in testbed.env or the environment}"    # This machine
WORKER_E_IP="${WORKER_E_IP:?set WORKER_E_IP in testbed.env or the environment}"

MASTER_ADDR="$WORKER_A_IP"
MASTER_PORT=29500
RENDEZVOUS_PORT=29501

MODEL_FLAVOR="${MODEL_FLAVOR:-debugmodel}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SEQ_LEN="${SEQ_LEN:-2048}"
MAX_STEPS="${MAX_STEPS:-1000}"
DTYPE="${DTYPE:-float32}"  # Use bfloat16 for 8B+ models

echo "======================================================================"
echo "Worker D (Rank 3) - Stays, Keeps Rank 3"
echo "======================================================================"
echo ""
echo "Model: $MODEL_FLAVOR (dtype: $DTYPE)"
echo ""
read -p "Press Enter to start Worker D..."

cd "$MIGRATION_DIR"

echo "Starting training as rank 3..."
echo "PID: $$"

exec python3 standalone_train.py \
    --mode train \
    --model-flavor "$MODEL_FLAVOR" \
    --dtype "$DTYPE" \
    --batch-size $BATCH_SIZE \
    --seq-len $SEQ_LEN \
    --max-steps $MAX_STEPS \
    --world-size 4 \
    --rank 3 \
    --master-addr "$MASTER_ADDR" \
    --master-port $MASTER_PORT \
    --rendezvous-host "$WORKER_A_IP" \
    --rendezvous-port $RENDEZVOUS_PORT \
    --new-master-port 29502
