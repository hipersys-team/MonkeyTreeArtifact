#!/bin/bash
# Worker B - Rank 1 - STAYS (becomes new master after migration)
# Machine: $WORKER_B_IP

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

# Network Configuration
WORKER_A_IP="${WORKER_A_IP:?set WORKER_A_IP in testbed.env or the environment}"    # Rank 0 (migrates)
WORKER_B_IP="${WORKER_B_IP:?set WORKER_B_IP in testbed.env or the environment}"    # This machine (rank 1, stays, becomes new master)
WORKER_C_IP="${WORKER_C_IP:?set WORKER_C_IP in testbed.env or the environment}"    # Rank 2 (stays)
WORKER_D_IP="${WORKER_D_IP:?set WORKER_D_IP in testbed.env or the environment}"    # Rank 3 (stays)
WORKER_E_IP="${WORKER_E_IP:?set WORKER_E_IP in testbed.env or the environment}"    # Replacement (joins)

MASTER_ADDR="$WORKER_A_IP"
MASTER_PORT=29500
CHECKPOINT_PORT=13337
RENDEZVOUS_PORT=29501

# Model Configuration
HIDDEN_SIZE=${HIDDEN_SIZE:-4096}
BATCH_SIZE=${BATCH_SIZE:-32}
EPOCHS=1000

echo "======================================================================"
echo "Worker B (Rank 1) - Stays, Becomes New Master"
echo "======================================================================"
echo ""
echo "Network:"
echo "  Worker A:     $WORKER_A_IP (rank 0, will migrate)"
echo "  This machine: $WORKER_B_IP (rank 1, stays, becomes rank 0)"
echo "  Worker C:     $WORKER_C_IP (rank 2, stays)"
echo "  Worker D:     $WORKER_D_IP (rank 3, stays)"
echo "  Worker E:     $WORKER_E_IP (replacement)"
echo ""
echo "======================================================================"
echo ""
read -p "Press Enter to start Worker B..."

cd "$PROJECT_DIR"

export MASTER_ADDR="$MASTER_ADDR"
export MASTER_PORT="$MASTER_PORT"
export WORLD_SIZE=4
export RANK=1
export LOCAL_RANK=0

echo ""
echo "Starting training as rank 1..."
echo ""

/usr/bin/python3 examples/ddp_live_migration_4worker.py \
    --mode train \
    --hidden-size $HIDDEN_SIZE \
    --batch-size $BATCH_SIZE \
    --epochs $EPOCHS \
    --world-size 4 \
    --rank 1 \
    --master-addr "$MASTER_ADDR" \
    --master-port $MASTER_PORT \
    --rendezvous-host "$WORKER_A_IP" \
    --rendezvous-port $RENDEZVOUS_PORT \
    --new-master-addr "$WORKER_B_IP" \
    --new-master-port 29502
