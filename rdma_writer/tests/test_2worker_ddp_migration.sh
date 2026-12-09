#!/bin/bash
# Test 2-Worker DDP Migration on Single Node
#
# This test runs a complete 2-worker DDP migration scenario:
#   - Workers A and B train together (both on same GPU, sharing via time-slicing)
#   - Migration triggered: A sends checkpoint to C, B saves to memory
#   - A exits, B waits for C
#   - C loads checkpoint, joins B
#   - B and C continue training together
#
# Requirements:
#   - 1 GPU (workers share via CUDA_VISIBLE_DEVICES=0)
#   - RDMA device (mlx5_0 or similar)
#
# Usage:
#   ./tests/test_2worker_ddp_migration.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Configuration
HIDDEN_SIZE=256                  # Small model for testing
BATCH_SIZE=8
CHECKPOINT_PORT=13337
RENDEZVOUS_PORT=29501
NCCL_PORT=29600
MASTER_PORT=29500

# Use smaller model to allow 2 workers on 1 GPU
export CUDA_VISIBLE_DEVICES=0

echo "======================================================================"
echo "2-Worker DDP Migration Test (Single Node)"
echo "======================================================================"
echo ""
echo "Configuration:"
echo "  Hidden size: $HIDDEN_SIZE"
echo "  Batch size: $BATCH_SIZE"
echo "  Checkpoint port: $CHECKPOINT_PORT"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo ""
echo "This test will:"
echo "  1. Start workers A (rank 0) and B (rank 1) training together"
echo "  2. Start worker C waiting for checkpoint"
echo "  3. Trigger migration on rank 0"
echo "  4. A sends checkpoint to C, B saves to memory"
echo "  5. A exits, B and C reform process group"
echo "  6. B and C continue training"
echo ""
echo "======================================================================"

cd "$PROJECT_DIR"

# Clean up any existing processes
echo ""
echo "[Cleanup] Killing any existing test processes..."
pkill -f "ddp_live_migration.py" 2>/dev/null || true
pkill -f "torchrun.*migration_test" 2>/dev/null || true
sleep 2

# Clean up logs
rm -f /tmp/ddp_migration_*.log

# Step 1: Start workers A and B (using torchrun for 2-worker DDP)
echo ""
echo "[Step 1/5] Starting workers A (rank 0) and B (rank 1)..."

torchrun \
    --standalone \
    --nproc_per_node=2 \
    examples/ddp_live_migration.py \
    --mode train \
    --hidden-size $HIDDEN_SIZE \
    --batch-size $BATCH_SIZE \
    --epochs 100 \
    --rendezvous-host localhost \
    --rendezvous-port $RENDEZVOUS_PORT \
    --nccl-init-method "tcp://localhost:$NCCL_PORT" \
    > /tmp/ddp_migration_ab.log 2>&1 &

AB_PID=$!
echo "  Workers A+B started (PID: $AB_PID)"
echo "  Log: /tmp/ddp_migration_ab.log"

# Wait for training to initialize
echo ""
echo "[Step 2/5] Waiting for training to initialize..."
sleep 10

# Check if training started
if ! ps -p $AB_PID > /dev/null 2>&1; then
    echo "ERROR: Training failed to start!"
    echo "Check log: /tmp/ddp_migration_ab.log"
    cat /tmp/ddp_migration_ab.log
    exit 1
fi

# Check for training progress in log
if grep -q "Step" /tmp/ddp_migration_ab.log 2>/dev/null; then
    echo "  ✓ Training started successfully"
    grep "Step" /tmp/ddp_migration_ab.log | tail -2
else
    echo "  Waiting for first training step..."
    sleep 5
    if grep -q "Step" /tmp/ddp_migration_ab.log 2>/dev/null; then
        echo "  ✓ Training started"
    else
        echo "  Warning: No training steps logged yet"
    fi
fi

# Step 3: Start worker C (checkpoint receiver)
echo ""
echo "[Step 3/5] Starting worker C (checkpoint receiver)..."

python examples/ddp_live_migration.py \
    --mode join \
    --hidden-size $HIDDEN_SIZE \
    --batch-size $BATCH_SIZE \
    --epochs 100 \
    --checkpoint-port $CHECKPOINT_PORT \
    --rendezvous-host localhost \
    --rendezvous-port $RENDEZVOUS_PORT \
    --nccl-init-method "tcp://localhost:$NCCL_PORT" \
    > /tmp/ddp_migration_c.log 2>&1 &

C_PID=$!
echo "  Worker C started (PID: $C_PID)"
echo "  Log: /tmp/ddp_migration_c.log"

# Wait for C to be ready
sleep 5

if ! ps -p $C_PID > /dev/null 2>&1; then
    echo "ERROR: Worker C failed to start!"
    cat /tmp/ddp_migration_c.log
    exit 1
fi

if grep -q "Server listening" /tmp/ddp_migration_c.log 2>/dev/null; then
    echo "  ✓ Worker C checkpoint server ready"
else
    echo "  Waiting for checkpoint server..."
    sleep 3
fi

# Step 4: Find rank 0 worker and trigger migration
echo ""
echo "[Step 4/5] Triggering migration on rank 0..."

# Find the Python process that's rank 0 (the one that will migrate)
# torchrun spawns child processes - we need to find them
WORKER_PIDS=$(pgrep -P $AB_PID 2>/dev/null || pgrep -f "ddp_live_migration.py --mode train" 2>/dev/null | head -2)

if [ -z "$WORKER_PIDS" ]; then
    echo "ERROR: Could not find worker processes"
    echo "Parent PID: $AB_PID"
    ps aux | grep ddp_live
    exit 1
fi

# Get the first worker (rank 0)
RANK0_PID=$(echo "$WORKER_PIDS" | head -1)
echo "  Found rank 0 worker PID: $RANK0_PID"

# Create migration config and trigger
echo "  Creating migration config..."
CONFIG_FILE="/tmp/migration_config_${RANK0_PID}.json"
cat > "$CONFIG_FILE" << EOF
{
  "destination_host": "localhost",
  "destination_port": $CHECKPOINT_PORT
}
EOF

echo "  Sending SIGUSR1 to trigger migration..."
kill -SIGUSR1 $RANK0_PID

# Step 5: Monitor migration
echo ""
echo "[Step 5/5] Monitoring migration..."
echo ""
echo "Waiting for migration to complete (timeout: 60s)..."

TIMEOUT=60
START_TIME=$(date +%s)

while true; do
    CURRENT_TIME=$(date +%s)
    ELAPSED=$((CURRENT_TIME - START_TIME))

    if [ $ELAPSED -gt $TIMEOUT ]; then
        echo ""
        echo "ERROR: Migration timeout!"
        echo ""
        echo "=== Worker A+B log (last 30 lines) ==="
        tail -30 /tmp/ddp_migration_ab.log
        echo ""
        echo "=== Worker C log (last 30 lines) ==="
        tail -30 /tmp/ddp_migration_c.log
        exit 1
    fi

    # Check if C received checkpoint and joined
    if grep -q "Joined process group" /tmp/ddp_migration_c.log 2>/dev/null || \
       grep -q "Process group initialized" /tmp/ddp_migration_c.log 2>/dev/null; then
        echo "  ✓ Worker C joined process group"
        break
    fi

    # Check if migration triggered
    if grep -q "Migration triggered" /tmp/ddp_migration_ab.log 2>/dev/null; then
        echo "  ✓ Migration triggered on rank 0"
    fi

    # Check if checkpoint sent
    if grep -q "Checkpoint sent" /tmp/ddp_migration_ab.log 2>/dev/null; then
        echo "  ✓ Checkpoint sent to C"
    fi

    # Check if C received checkpoint
    if grep -q "Received checkpoint" /tmp/ddp_migration_c.log 2>/dev/null; then
        echo "  ✓ Worker C received checkpoint"
    fi

    sleep 2
done

# Wait a bit for training to resume
echo ""
echo "Waiting for training to resume..."
sleep 10

# Check results
echo ""
echo "======================================================================"
echo "Test Results"
echo "======================================================================"

# Check if B+C are still running and training
if grep -q "Process group reformed" /tmp/ddp_migration_ab.log 2>/dev/null; then
    echo "✓ Worker B reformed process group"
else
    echo "✗ Worker B did not reform process group"
fi

if grep -q "Continuing training" /tmp/ddp_migration_c.log 2>/dev/null; then
    echo "✓ Worker C continuing training"
else
    echo "✗ Worker C not continuing training"
fi

# Show final training progress
echo ""
echo "=== Final training progress ==="
echo ""
echo "Worker A+B log (last 20 lines):"
tail -20 /tmp/ddp_migration_ab.log
echo ""
echo "Worker C log (last 20 lines):"
tail -20 /tmp/ddp_migration_c.log

# Cleanup
echo ""
echo "======================================================================"
echo "Cleaning up..."
echo "======================================================================"
kill $C_PID 2>/dev/null || true
kill $AB_PID 2>/dev/null || true
pkill -f "ddp_live_migration.py" 2>/dev/null || true

echo ""
echo "Test complete! Check logs at /tmp/ddp_migration_*.log"
