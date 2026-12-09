#!/bin/bash
# Trigger Migration Script
# This script sends SIGUSR1 to the migrating worker (Server A, rank 0)
# to initiate the live migration to Server C.
#
# Usage: ./trigger_migration.sh <PID> <DEST_HOST> <DEST_PORT>

set -e

if [ $# -lt 3 ]; then
    echo "Usage: $0 <PID> <DEST_HOST> <DEST_PORT>"
    echo ""
    echo "Arguments:"
    echo "  PID        - Process ID of the rank 0 worker (Server A)"
    echo "  DEST_HOST  - Hostname/IP of Server C (destination)"
    echo "  DEST_PORT  - Port where Server C is listening for checkpoint"
    echo ""
    echo "Example:"
    echo "  # Find the rank 0 process"
    echo "  PID=\$(pgrep -f 'fsdp_live_migration.*rank.*0' | head -1)"
    echo "  "
    echo "  # Trigger migration to localhost:13337"
    echo "  $0 \$PID localhost 13337"
    exit 1
fi

PID=$1
DEST_HOST=$2
DEST_PORT=$3

echo "==================================================================="
echo "Triggering Migration"
echo "==================================================================="
echo "Target PID: $PID"
echo "Destination: ${DEST_HOST}:${DEST_PORT}"
echo "==================================================================="
echo ""

# Check if process exists
if ! ps -p $PID > /dev/null; then
    echo "Error: Process $PID not found"
    exit 1
fi

# Create a temporary file with migration info
# The process will read this when it receives SIGUSR1
MIGRATION_INFO_FILE="/tmp/migration_info_${PID}.txt"
echo "${DEST_HOST}:${DEST_PORT}" > "$MIGRATION_INFO_FILE"

echo "Created migration info file: $MIGRATION_INFO_FILE"
echo "Content: $(cat $MIGRATION_INFO_FILE)"
echo ""

# Send SIGUSR1 to trigger migration
echo "Sending SIGUSR1 to process $PID..."
kill -SIGUSR1 $PID

echo "✓ Migration signal sent!"
echo ""
echo "Monitor the logs to see:"
echo "  1. Server A checkpointing and sending state to Server C"
echo "  2. Server C receiving checkpoint and joining"
echo "  3. Server B + C continuing training together"
