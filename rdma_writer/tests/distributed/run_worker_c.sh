#!/bin/bash
# Run Worker C - The backup node that receives the migrated checkpoint
#
# Machine: $WORKER_C_IP
# Role: Receives checkpoint from A, joins B, continues training
#
# Usage:
#   ./tests/distributed/run_worker_c.sh

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

# ============================================================================
# Network Configuration
# ============================================================================
WORKER_A_IP="${WORKER_A_IP:?set WORKER_A_IP in testbed.env or the environment}"    # Rank 0 (will migrate)
WORKER_B_IP="${WORKER_B_IP:?set WORKER_B_IP in testbed.env or the environment}"    # Rank 1 (stays)
WORKER_C_IP="${WORKER_C_IP:?set WORKER_C_IP in testbed.env or the environment}"    # This machine (receives checkpoint)

# After migration, B becomes rank 0 (master) and C becomes rank 1
NEW_MASTER_ADDR="$WORKER_B_IP"
NEW_MASTER_PORT=29502         # Different port for new process group
CHECKPOINT_PORT=13337
RENDEZVOUS_PORT=29501         # TCPStore for migration coordination

# ============================================================================
# Model Configuration
# ============================================================================
HIDDEN_SIZE=${HIDDEN_SIZE:-4096}   # ~300MB model
BATCH_SIZE=${BATCH_SIZE:-32}
EPOCHS=1000

echo "======================================================================"
echo "Worker C - Migration Destination"
echo "======================================================================"
echo ""
echo "Network:"
echo "  Worker A:     $WORKER_A_IP (will migrate away)"
echo "  Worker B:     $WORKER_B_IP (will become new master)"
echo "  This machine: $WORKER_C_IP (receiving checkpoint)"
echo ""
echo "Model:"
echo "  Hidden size: $HIDDEN_SIZE"
echo "  Batch size:  $BATCH_SIZE"
echo ""
echo "Ports:"
echo "  Checkpoint server: $CHECKPOINT_PORT (waiting for A's checkpoint)"
echo "  Rendezvous:        $RENDEZVOUS_PORT"
echo "  New NCCL master:   $NEW_MASTER_PORT (after migration)"
echo ""
echo "======================================================================"
echo ""
echo "This worker will:"
echo "  1. Start checkpoint server on port $CHECKPOINT_PORT"
echo "  2. Wait for checkpoint from Worker A"
echo "  3. Load checkpoint and signal ready"
echo "  4. Join Worker B in new process group"
echo "  5. Continue training"
echo ""
echo "======================================================================"
echo ""
read -p "Press Enter to start Worker C..."

cd "$PROJECT_DIR"

echo ""
echo "Starting checkpoint server and waiting for migration..."
echo ""

# Note: rendezvous-host uses C's own IP since C is the barrier master
# B will connect to this address after migration
/usr/bin/python3 examples/ddp_live_migration.py \
    --mode join \
    --hidden-size $HIDDEN_SIZE \
    --batch-size $BATCH_SIZE \
    --epochs $EPOCHS \
    --checkpoint-port $CHECKPOINT_PORT \
    --rendezvous-host "$WORKER_C_IP" \
    --rendezvous-port $RENDEZVOUS_PORT \
    --nccl-init-method "tcp://${NEW_MASTER_ADDR}:${NEW_MASTER_PORT}"
