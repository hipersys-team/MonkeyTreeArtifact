#!/bin/bash
# Run source training worker for elastic migration test
#
# Usage:
#   ./tests/run_source.sh
#
# The destination is specified when triggering migration (not here)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Configuration for ~24GB model+optimizer
HIDDEN_SIZE=16384

echo "======================================================================"
echo "Elastic Migration - SOURCE SERVER"
echo "======================================================================"
echo ""
echo "Configuration:"
echo "  Process PID: $$"
echo "  Hidden size: $HIDDEN_SIZE (~24GB model+optimizer)"
echo ""
echo "Starting training..."
echo ""
echo "To trigger migration, run (on this server or another terminal):"
echo "  ./tests/trigger_migration.sh $$ <DEST_HOST> <DEST_PORT>"
echo ""
echo "Example:"
echo "  ./tests/trigger_migration.sh $$ 192.0.2.14 13337"
echo ""
echo "======================================================================"
echo ""

# Run source - use exec to replace shell with Python (same PID)
cd "$PROJECT_DIR"
exec python3 examples/elastic_migration_mvp.py --mode source --hidden-size "$HIDDEN_SIZE"
