#!/bin/bash
# Run destination server for elastic migration test
#
# Usage:
#   ./tests/run_destination.sh [port]
#
# Example:
#   ./tests/run_destination.sh 13337

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Configuration
PORT=${1:-13337}
TIMEOUT=300  # 5 minutes
CONTINUE_STEPS=20
HIDDEN_SIZE=16384              # ~24GB model+optimizer
WRITE_BUFFER_SIZE=34359738368  # 32GB

echo "======================================================================"
echo "Elastic Migration - DESTINATION SERVER"
echo "======================================================================"
echo ""
echo "Configuration:"
echo "  Port: $PORT"
echo "  Timeout: ${TIMEOUT}s"
echo "  Continue steps after migration: $CONTINUE_STEPS"
echo "  Hidden size: $HIDDEN_SIZE (~24GB model+optimizer)"
echo "  Write buffer: $((WRITE_BUFFER_SIZE / 1024 / 1024 / 1024))GB"
echo ""
echo "Waiting for checkpoint from source server..."
echo "To trigger migration on source, run:"
echo "  ./tests/trigger_migration.sh <SOURCE_PID> <THIS_HOST> $PORT"
echo ""
echo "======================================================================"
echo ""

# Run destination
cd "$PROJECT_DIR"
python3 examples/elastic_migration_mvp.py \
    --mode destination \
    --port "$PORT" \
    --timeout "$TIMEOUT" \
    --continue-steps "$CONTINUE_STEPS" \
    --hidden-size "$HIDDEN_SIZE" \
    --write-buffer-size "$WRITE_BUFFER_SIZE"

echo ""
echo "======================================================================"
echo "Destination complete!"
echo "======================================================================"
