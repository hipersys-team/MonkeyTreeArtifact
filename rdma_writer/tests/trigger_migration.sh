#!/bin/bash
# Trigger migration on source worker via SIGUSR1
#
# Usage:
#   ./tests/trigger_migration.sh <source_pid> <destination_host> [destination_port]
#
# Example:
#   ./tests/trigger_migration.sh 12345 192.0.2.3 13337

set -e

if [ $# -lt 2 ]; then
    echo "Usage: $0 <source_pid> <destination_host> [destination_port]"
    echo ""
    echo "Example:"
    echo "  $0 12345 192.0.2.3 13337"
    echo ""
    echo "To find the source PID, run:"
    echo "  pgrep -f 'elastic_migration_mvp.py --mode source'"
    exit 1
fi

SOURCE_PID=$1
DEST_HOST=$2
DEST_PORT=${3:-13337}

echo "======================================================================"
echo "Triggering Elastic Migration"
echo "======================================================================"
echo ""
echo "Configuration:"
echo "  Source PID: $SOURCE_PID"
echo "  Destination: $DEST_HOST:$DEST_PORT"
echo ""

# Check if process exists
if ! kill -0 $SOURCE_PID 2>/dev/null; then
    echo "ERROR: Process $SOURCE_PID does not exist or is not accessible"
    exit 1
fi

# Create migration config file
CONFIG_FILE="/tmp/migration_config_${SOURCE_PID}.json"

cat > "$CONFIG_FILE" << EOF
{
  "destination_host": "$DEST_HOST",
  "destination_port": $DEST_PORT
}
EOF

echo "Created migration config: $CONFIG_FILE"
cat "$CONFIG_FILE"
echo ""

# Send SIGUSR1 signal
echo "Sending SIGUSR1 to process $SOURCE_PID..."
kill -SIGUSR1 $SOURCE_PID

echo ""
echo "======================================================================"
echo "Migration triggered!"
echo "======================================================================"
echo ""
echo "The source worker will:"
echo "  1. Complete current training iteration"
echo "  2. Save checkpoint to $DEST_HOST:$DEST_PORT via RDMA"
echo "  3. Exit cleanly"
echo ""
echo "Check source and destination logs for progress."
