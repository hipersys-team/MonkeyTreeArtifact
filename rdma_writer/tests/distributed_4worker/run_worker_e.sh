#!/bin/bash
# Worker E - REPLACEMENT (joins after A migrates)
# Machine: $WORKER_E_IP

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

# Network Configuration
WORKER_A_IP="${WORKER_A_IP:?set WORKER_A_IP in testbed.env or the environment}"    # Rank 0 (migrates)
WORKER_B_IP="${WORKER_B_IP:?set WORKER_B_IP in testbed.env or the environment}"    # Rank 1 (stays, becomes new master)
WORKER_C_IP="${WORKER_C_IP:?set WORKER_C_IP in testbed.env or the environment}"    # Rank 2 (stays)
WORKER_D_IP="${WORKER_D_IP:?set WORKER_D_IP in testbed.env or the environment}"    # Rank 3 (stays)
WORKER_E_IP="${WORKER_E_IP:?set WORKER_E_IP in testbed.env or the environment}"    # This machine (replacement, joins as rank 3)

CHECKPOINT_PORT=13337
RENDEZVOUS_PORT=29501
NEW_MASTER_PORT=29502

# Model Configuration
HIDDEN_SIZE=${HIDDEN_SIZE:-4096}
BATCH_SIZE=${BATCH_SIZE:-32}
EPOCHS=1000

echo "======================================================================"
echo "Worker E - Replacement (Joins After Migration)"
echo "======================================================================"
echo ""
echo "Network:"
echo "  Worker A:     $WORKER_A_IP (rank 0, will migrate)"
echo "  Worker B:     $WORKER_B_IP (rank 1, stays, becomes rank 0)"
echo "  Worker C:     $WORKER_C_IP (rank 2, stays, becomes rank 1)"
echo "  Worker D:     $WORKER_D_IP (rank 3, stays, becomes rank 2)"
echo "  This machine: $WORKER_E_IP (replacement, joins as rank 3)"
echo ""
echo "Ports:"
echo "  Checkpoint server: $CHECKPOINT_PORT"
echo "  Rendezvous:        $RENDEZVOUS_PORT"
echo "  New NCCL master:   $NEW_MASTER_PORT (on $WORKER_B_IP after migration)"
echo ""
echo "======================================================================"
echo ""
echo "This worker will:"
echo "  1. Start checkpoint server on port $CHECKPOINT_PORT"
echo "  2. Wait for checkpoint from Worker A"
echo "  3. Load checkpoint and signal ready"
echo "  4. Join Workers B, C, D in new process group as rank 3"
echo "  5. Continue training"
echo ""
echo "======================================================================"
echo ""
read -p "Press Enter to start Worker E..."

cd "$PROJECT_DIR"

echo ""
echo "Starting checkpoint server and waiting for migration..."
echo ""

/usr/bin/python3 examples/ddp_live_migration_4worker.py \
    --mode join \
    --hidden-size $HIDDEN_SIZE \
    --batch-size $BATCH_SIZE \
    --epochs $EPOCHS \
    --world-size 4 \
    --checkpoint-port $CHECKPOINT_PORT \
    --rendezvous-host "$WORKER_E_IP" \
    --rendezvous-port $RENDEZVOUS_PORT \
    --new-master-addr "$WORKER_B_IP" \
    --new-master-port $NEW_MASTER_PORT
