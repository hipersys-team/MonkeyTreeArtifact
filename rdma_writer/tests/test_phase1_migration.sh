#!/bin/bash
# Test Phase 1: Single-worker elastic migration with SIGUSR1 signal
#
# This test demonstrates the MVP migration scenario:
# 1. Start destination server
# 2. Start source training worker
# 3. Trigger migration via SIGUSR1
# 4. Verify checkpoint transfer and training continuation

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "======================================================================"
echo "Phase 1 Test: Single-Worker Elastic Migration"
echo "======================================================================"
echo ""

# Cleanup function
cleanup() {
    echo ""
    echo "Cleaning up processes..."
    if [ -n "$DEST_PID" ] && kill -0 $DEST_PID 2>/dev/null; then
        kill $DEST_PID 2>/dev/null || true
    fi
    if [ -n "$SOURCE_PID" ] && kill -0 $SOURCE_PID 2>/dev/null; then
        kill $SOURCE_PID 2>/dev/null || true
    fi
    # Clean up migration config files
    rm -f /tmp/migration_config_*.json
    wait 2>/dev/null || true
}

trap cleanup EXIT INT TERM

# Step 1: Start destination server
echo "[Step 1/5] Starting destination server..."
python3 "$PROJECT_DIR/examples/elastic_migration_mvp.py" \
    --mode destination \
    --port 13337 \
    --timeout 120 \
    --continue-steps 10 \
    > /tmp/test_destination.log 2>&1 &

DEST_PID=$!
echo "  Destination PID: $DEST_PID"
sleep 2

# Check if destination is running
if ! kill -0 $DEST_PID 2>/dev/null; then
    echo "  ERROR: Destination failed to start!"
    cat /tmp/test_destination.log
    exit 1
fi
echo "  ✓ Destination running"

# Step 2: Start source training worker
echo ""
echo "[Step 2/5] Starting source training worker..."
python3 "$PROJECT_DIR/examples/elastic_migration_mvp.py" \
    --mode source \
    --dest-host localhost \
    --dest-port 13337 \
    > /tmp/test_source.log 2>&1 &

SOURCE_PID=$!
echo "  Source PID: $SOURCE_PID"
sleep 3

# Check if source is running
if ! kill -0 $SOURCE_PID 2>/dev/null; then
    echo "  ERROR: Source failed to start!"
    cat /tmp/test_source.log
    exit 1
fi
echo "  ✓ Source running"

# Step 3: Let it train for a bit
echo ""
echo "[Step 3/5] Letting source train for 5 seconds..."
sleep 5

# Step 4: Trigger migration
echo ""
echo "[Step 4/5] Triggering migration with SIGUSR1..."

# Create migration config
cat > /tmp/migration_config_${SOURCE_PID}.json << EOF
{
  "destination_host": "localhost",
  "destination_port": 13337
}
EOF

echo "  Migration config created: /tmp/migration_config_${SOURCE_PID}.json"
echo "  Sending SIGUSR1 to PID $SOURCE_PID..."
kill -SIGUSR1 $SOURCE_PID

# Step 5: Wait for completion
echo ""
echo "[Step 5/5] Waiting for migration to complete..."

# Wait for source to exit (it should exit after migration)
WAIT_COUNT=0
while kill -0 $SOURCE_PID 2>/dev/null; do
    sleep 1
    WAIT_COUNT=$((WAIT_COUNT + 1))
    if [ $WAIT_COUNT -gt 30 ]; then
        echo "  ERROR: Source did not exit after 30 seconds"
        echo ""
        echo "=== Source Log ==="
        cat /tmp/test_source.log
        exit 1
    fi
done

echo "  ✓ Source exited after migration"

# Wait for destination to complete training continuation
WAIT_COUNT=0
while kill -0 $DEST_PID 2>/dev/null; do
    sleep 1
    WAIT_COUNT=$((WAIT_COUNT + 1))
    if [ $WAIT_COUNT -gt 60 ]; then
        echo "  WARNING: Destination still running after 60 seconds, stopping..."
        kill $DEST_PID 2>/dev/null || true
        break
    fi
done

echo ""
echo "======================================================================"
echo "Test Results"
echo "======================================================================"

# Check for success indicators in logs
echo ""
echo "=== Source Log (last 30 lines) ==="
tail -30 /tmp/test_source.log
echo ""

echo "=== Destination Log (last 30 lines) ==="
tail -30 /tmp/test_destination.log
echo ""

# Verify migration success
if grep -q "MIGRATION COMPLETE" /tmp/test_source.log && \
   grep -q "Received checkpoint" /tmp/test_destination.log && \
   grep -q "DESTINATION COMPLETE" /tmp/test_destination.log; then
    echo "======================================================================"
    echo "✓ PHASE 1 TEST PASSED"
    echo "======================================================================"
    echo "  - Source triggered migration successfully"
    echo "  - Destination received checkpoint"
    echo "  - Destination continued training"
    echo ""
    exit 0
else
    echo "======================================================================"
    echo "✗ PHASE 1 TEST FAILED"
    echo "======================================================================"
    echo "  Check logs above for details"
    echo ""
    exit 1
fi
