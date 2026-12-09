#!/bin/bash
# Trigger migration on Worker A (rank 0)
#
# Run this from Worker A's machine after training has started
# and Worker C is ready to receive the checkpoint.
#
# Usage:
#   ./tests/distributed/trigger_migration.sh [worker_a_pid]
#
# If PID is not provided, it will try to find the process automatically.

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

WORKER_C_IP="${WORKER_C_IP:?set WORKER_C_IP in testbed.env or the environment}"
CHECKPOINT_PORT=13337

echo "======================================================================"
echo "Triggering Migration: A -> C"
echo "======================================================================"
echo ""

# Find Worker A PID
if [ -n "$1" ]; then
    WORKER_A_PID="$1"
else
    echo "Searching for Worker A process..."
    WORKER_A_PID=$(pgrep -f "ddp_live_migration.py.*--mode train" | head -1)

    if [ -z "$WORKER_A_PID" ]; then
        echo "ERROR: Could not find Worker A process!"
        echo ""
        echo "Make sure Worker A is running, then either:"
        echo "  1. Provide the PID: $0 <pid>"
        echo "  2. Or find it with: pgrep -f 'ddp_live_migration.py.*--mode train'"
        exit 1
    fi
fi

echo "Worker A PID: $WORKER_A_PID"
echo "Destination:  $WORKER_C_IP:$CHECKPOINT_PORT"
echo ""

# Verify process exists
if ! kill -0 $WORKER_A_PID 2>/dev/null; then
    echo "ERROR: Process $WORKER_A_PID does not exist!"
    exit 1
fi

# Create migration config
CONFIG_FILE="/tmp/migration_config_${WORKER_A_PID}.json"
cat > "$CONFIG_FILE" << EOF
{
  "destination_host": "$WORKER_C_IP",
  "destination_port": $CHECKPOINT_PORT
}
EOF

echo "Created config: $CONFIG_FILE"
cat "$CONFIG_FILE"
echo ""

# Send signal
echo "Sending SIGUSR1 to Worker A..."
kill -SIGUSR1 $WORKER_A_PID

echo ""
echo "======================================================================"
echo "Migration triggered!"
echo "======================================================================"
echo ""
echo "Watch the logs on each machine:"
echo "  - Worker A (${WORKER_A_IP}): Should save checkpoint and exit"
echo "  - Worker B (${WORKER_B_IP}): Should wait for C, then reform group"
echo "  - Worker C (${WORKER_C_IP}): Should receive checkpoint and join B"
echo ""
