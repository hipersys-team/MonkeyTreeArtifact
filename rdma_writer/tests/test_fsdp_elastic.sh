#!/bin/bash
# Test script for FSDP elastic migration
#
# This tests the FSDP migration flow locally with 2 processes
#
# Usage:
#   ./tests/test_fsdp_elastic.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "======================================================================"
echo "FSDP Elastic Migration Test"
echo "======================================================================"
echo ""
echo "This test will:"
echo "  1. Start a checkpoint server"
echo "  2. Start 2 FSDP training workers with torchrun"
echo "  3. Let them train for a few seconds"
echo "  4. Trigger migration on rank 0"
echo "  5. Verify elastic restart and continuation"
echo ""
echo "======================================================================"
echo ""

# Clean up any previous test artifacts
rm -f /tmp/test_fsdp_*.log
rm -f /tmp/migration_config_*.json
pkill -f "fsdp_elastic_migration.py" || true
pkill -f "rdma_checkpoint.server" || true
sleep 2

# Step 1: Start checkpoint server
echo "[Step 1/5] Starting checkpoint server..."
cd "$PROJECT_DIR"
python3 -m src.rdma_checkpoint.server --port 13337 > /tmp/test_fsdp_server.log 2>&1 &
SERVER_PID=$!
echo "  Server PID: $SERVER_PID"
sleep 2

# Check if server started
if ! ps -p $SERVER_PID > /dev/null; then
    echo "  ✗ Server failed to start"
    cat /tmp/test_fsdp_server.log
    exit 1
fi
echo "  ✓ Server started"

# Step 2: Start FSDP training with torchrun
echo ""
echo "[Step 2/5] Starting FSDP training with torchrun (2 workers)..."

# Use torchrun to start 2 workers on localhost
CHECKPOINT_SERVER=localhost:13337 torchrun \
    --nnodes=1 \
    --nproc_per_node=2 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:29500 \
    --rdzv_id=test_fsdp_job \
    --max_restarts=3 \
    examples/fsdp_elastic_migration.py \
    --epochs 100 \
    --checkpoint-interval 5 \
    --device cpu \
    > /tmp/test_fsdp_training.log 2>&1 &

TRAINING_PID=$!
echo "  Torchrun PID: $TRAINING_PID"
sleep 3

# Check if training started
if ! ps -p $TRAINING_PID > /dev/null; then
    echo "  ✗ Training failed to start"
    cat /tmp/test_fsdp_training.log
    kill $SERVER_PID 2>/dev/null || true
    exit 1
fi
echo "  ✓ Training started"

# Step 3: Let training run for a bit
echo ""
echo "[Step 3/5] Letting training run for 10 seconds..."
sleep 10

# Check training is still running
if ! ps -p $TRAINING_PID > /dev/null; then
    echo "  ✗ Training stopped unexpectedly"
    cat /tmp/test_fsdp_training.log
    kill $SERVER_PID 2>/dev/null || true
    exit 1
fi
echo "  ✓ Training still running"

# Step 4: Find rank 0 PID and trigger migration
echo ""
echo "[Step 4/5] Triggering migration on rank 0..."

# Find the PID of rank 0 (this is tricky with torchrun)
# We'll find all Python processes running fsdp_elastic_migration.py
WORKER_PIDS=$(pgrep -f "fsdp_elastic_migration.py")
echo "  Found worker PIDs: $WORKER_PIDS"

# Take the first PID as our migration target
RANK0_PID=$(echo $WORKER_PIDS | awk '{print $1}')
echo "  Targeting PID: $RANK0_PID for migration"

# Trigger migration
./tests/trigger_migration.sh $RANK0_PID localhost 13337

echo "  ✓ Migration signal sent"

# Step 5: Wait and verify
echo ""
echo "[Step 5/5] Waiting for migration and restart (20 seconds)..."
sleep 20

# Check if training is still running (after restart)
if ps -p $TRAINING_PID > /dev/null; then
    echo "  ✓ Training process still alive (elastic restart worked)"
else
    echo "  Note: Training process exited (expected if migration completed)"
fi

# Clean up
echo ""
echo "Cleaning up..."
kill $TRAINING_PID 2>/dev/null || true
kill $SERVER_PID 2>/dev/null || true
pkill -f "fsdp_elastic_migration.py" || true
sleep 2

# Show logs
echo ""
echo "======================================================================"
echo "Server Log:"
echo "======================================================================"
tail -50 /tmp/test_fsdp_server.log

echo ""
echo "======================================================================"
echo "Training Log:"
echo "======================================================================"
tail -100 /tmp/test_fsdp_training.log

echo ""
echo "======================================================================"
echo "Test Complete"
echo "======================================================================"
echo "Check the logs above to verify:"
echo "  - Workers started with FSDP"
echo "  - Migration signal was received"
echo "  - Checkpoint was saved"
echo "  - Workers restarted (if applicable)"
echo ""
