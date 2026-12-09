#!/bin/bash
# Full Test Script - Single Node
# This script demonstrates how to run all three servers on a single machine
# for testing the live migration flow.
#
# Requirements:
#   - 4 terminal windows
#   - Run each command in a separate terminal
#
# This script provides the commands to copy-paste into each terminal.

set -e

MODE="${1:-help}"

if [ "$MODE" == "help" ]; then
    echo "==================================================================="
    echo "Live Migration Full Test - Single Node"
    echo "==================================================================="
    echo ""
    echo "This test requires 4 terminal windows. Follow these steps:"
    echo ""
    echo "TERMINAL 1 - Server A (Rank 0):"
    echo "  cd $(pwd)"
    echo "  export MASTER_ADDR=localhost"
    echo "  export B_HOST=localhost"
    echo "  ./tests/migration/run_server_a.sh"
    echo ""
    echo "TERMINAL 2 - Server B (Rank 1):"
    echo "  cd $(pwd)"
    echo "  export MASTER_ADDR=localhost"
    echo "  export B_HOST=localhost"
    echo "  ./tests/migration/run_server_b.sh"
    echo ""
    echo "TERMINAL 3 - Server C (Replacement):"
    echo "  cd $(pwd)"
    echo "  export B_HOST=localhost"
    echo "  ./tests/migration/run_server_c.sh"
    echo ""
    echo "TERMINAL 4 - Trigger Migration:"
    echo "  cd $(pwd)"
    echo "  # Wait for training to start (watch Terminal 1 & 2 logs)"
    echo "  # Then run:"
    echo "  PID=\$(pgrep -f 'torchrun.*node_rank.*0' | head -1)"
    echo "  ./tests/migration/trigger_migration.sh \$PID localhost 13337"
    echo ""
    echo "==================================================================="
    echo ""
    echo "Expected Behavior:"
    echo "  1. Terminal 1 & 2 start training together (A + B)"
    echo "  2. Terminal 3 waits for checkpoint"
    echo "  3. Terminal 4 sends migration signal to A"
    echo "  4. Terminal 1 (A) checkpoints, sends to C, and exits"
    echo "  5. Terminal 3 (C) receives checkpoint and joins training"
    echo "  6. Terminal 2 (B) and Terminal 3 (C) continue training together"
    echo ""
    echo "==================================================================="
    echo ""
    echo "Quick Start (run in background):"
    echo "  $0 auto"
    echo ""
    exit 0
fi

if [ "$MODE" == "auto" ]; then
    echo "==================================================================="
    echo "Running Automated Test"
    echo "==================================================================="
    echo ""
    echo "This will start all servers in the background."
    echo "You can monitor logs in: /tmp/migration_test_*.log"
    echo ""

    export MASTER_ADDR=localhost
    export B_HOST=localhost

    # Clean up old logs
    rm -f /tmp/migration_test_*.log

    # Start Server A in background
    echo "Starting Server A (Rank 0)..."
    ./tests/migration/run_server_a.sh > /tmp/migration_test_a.log 2>&1 &
    PID_A=$!
    echo "  Server A PID: $PID_A"

    # Start Server B in background
    echo "Starting Server B (Rank 1)..."
    ./tests/migration/run_server_b.sh > /tmp/migration_test_b.log 2>&1 &
    PID_B=$!
    echo "  Server B PID: $PID_B"

    # Wait for training to initialize
    echo ""
    echo "Waiting 10 seconds for training to start..."
    sleep 10

    # Start Server C in background
    echo ""
    echo "Starting Server C (Replacement)..."
    ./tests/migration/run_server_c.sh > /tmp/migration_test_c.log 2>&1 &
    PID_C=$!
    echo "  Server C PID: $PID_C"

    # Wait a bit more
    echo ""
    echo "Waiting 5 seconds before triggering migration..."
    sleep 5

    # Find the actual torchrun process (not the shell script)
    echo ""
    echo "Finding rank 0 worker process..."
    WORKER_PID=$(pgrep -f 'python.*fsdp_live_migration.*' | head -1)

    if [ -z "$WORKER_PID" ]; then
        echo "Error: Could not find worker process"
        echo "Check logs at /tmp/migration_test_*.log"
        exit 1
    fi

    echo "  Worker PID: $WORKER_PID"

    # Trigger migration
    echo ""
    echo "Triggering migration..."
    ./tests/migration/trigger_migration.sh $WORKER_PID localhost 13337

    echo ""
    echo "==================================================================="
    echo "Test running in background"
    echo "==================================================================="
    echo ""
    echo "Monitor logs:"
    echo "  tail -f /tmp/migration_test_a.log  # Server A (should exit after migration)"
    echo "  tail -f /tmp/migration_test_b.log  # Server B (should continue)"
    echo "  tail -f /tmp/migration_test_c.log  # Server C (should join and continue)"
    echo ""
    echo "Process IDs:"
    echo "  Server A: $PID_A"
    echo "  Server B: $PID_B"
    echo "  Server C: $PID_C"
    echo ""
    echo "To stop all:"
    echo "  kill $PID_A $PID_B $PID_C"
    echo ""
    exit 0
fi

echo "Unknown mode: $MODE"
echo "Usage: $0 [help|auto]"
exit 1
