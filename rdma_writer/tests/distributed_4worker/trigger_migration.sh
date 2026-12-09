#!/bin/bash
# Trigger migration for 4-worker setup
#
# This script sends SIGUSR1 to Worker A to trigger migration.
# Worker A will send checkpoint to Worker E and exit.

set -e

TESTBED_ENV="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/testbed.env"
[ -f "$TESTBED_ENV" ] && source "$TESTBED_ENV"  # worker IPs; see testbed.env.example

WORKER_A_IP="${WORKER_A_IP:?set WORKER_A_IP in testbed.env or the environment}"
WORKER_E_IP="${WORKER_E_IP:?set WORKER_E_IP in testbed.env or the environment}"
CHECKPOINT_PORT=13337

# Get Worker A's PID
if [ -z "$1" ]; then
    echo "Usage: $0 <WORKER_A_PID>"
    echo ""
    echo "Get Worker A's PID from its terminal output (the second PID shown), then run:"
    echo "  $0 <PID>"
    echo ""
    echo "Note: Use the PID shown after 'Device: cuda:0', not the first one."
    echo "Example: if you see 'PID: 372430', use 372430"
    exit 1
fi

WORKER_A_PID=$1

echo "======================================================================"
echo "Triggering Migration"
echo "======================================================================"
echo ""
echo "Worker A PID: $WORKER_A_PID"
echo "Worker A IP:  $WORKER_A_IP"
echo "Destination:  $WORKER_E_IP:$CHECKPOINT_PORT"
echo ""
echo "======================================================================"
echo ""
read -p "Press Enter to trigger migration..."

# Create JSON config file that the signal handler expects
CONFIG_FILE="/tmp/migration_config_${WORKER_A_PID}.json"
CONFIG_CONTENT="{\"destination_host\": \"${WORKER_E_IP}\", \"destination_port\": ${CHECKPOINT_PORT}}"

echo "Creating config file: $CONFIG_FILE"
echo "Content: $CONFIG_CONTENT"

# Check if we're on Worker A's machine or need to SSH
if hostname -I | grep -q "$WORKER_A_IP"; then
    # We're on Worker A's machine
    echo "$CONFIG_CONTENT" > "$CONFIG_FILE"
    echo "Sending SIGUSR1 to PID $WORKER_A_PID..."
    kill -USR1 $WORKER_A_PID
else
    # Remote - need to SSH
    echo "SSHing to $WORKER_A_IP to create config and send signal..."
    ssh $WORKER_A_IP "echo '$CONFIG_CONTENT' > $CONFIG_FILE && kill -USR1 $WORKER_A_PID"
fi

echo ""
echo "Migration signal sent!"
echo "Watch the worker terminals for progress."
