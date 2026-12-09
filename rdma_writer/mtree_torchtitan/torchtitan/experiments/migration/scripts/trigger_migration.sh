#!/bin/bash
# Trigger migration by creating config file and sending SIGUSR1
#
# Usage:
#   ./trigger_migration.sh <PID> [DEST_HOST] [DEST_PORT]
#
# Examples:
#   ./trigger_migration.sh 12345                    # Uses $WORKER_E_IP:13337
#   ./trigger_migration.sh 12345 localhost          # Uses localhost:13337
#   ./trigger_migration.sh 12345 <host> 13338       # Custom host and port

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

if [ -z "$1" ]; then
    echo "Usage: $0 <PID> [DEST_HOST] [DEST_PORT]"
    echo ""
    echo "Arguments:"
    echo "  PID        Process ID of rank 0 worker (required)"
    echo "  DEST_HOST  Destination host (default: \$WORKER_E_IP from testbed.env)"
    echo "  DEST_PORT  Destination port (default: 13337)"
    echo ""
    echo "Examples:"
    echo "  $0 12345                       # Default destination"
    echo "  $0 12345 localhost             # Local test"
    echo "  $0 12345 <host> 13338          # Custom"
    exit 1
fi

PID=$1
DEST_HOST=${2:-${WORKER_E_IP:?pass DEST_HOST or set WORKER_E_IP in testbed.env}}
DEST_PORT=${3:-13337}

CONFIG_FILE="/tmp/migration_config_${PID}.json"

echo "Creating migration config: $CONFIG_FILE"
echo "{\"destination_host\": \"${DEST_HOST}\", \"destination_port\": ${DEST_PORT}}" > "$CONFIG_FILE"

echo "Sending SIGUSR1 to PID $PID..."
kill -USR1 $PID

echo "Migration triggered! Destination: ${DEST_HOST}:${DEST_PORT}"
