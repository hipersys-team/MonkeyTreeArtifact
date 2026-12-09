#!/bin/bash
# Run all Phase 1 and Phase 2 tests

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "======================================================================"
echo "Running All Elastic Migration Tests"
echo "======================================================================"
echo ""

# Track overall success
ALL_SUCCESS=true

# Phase 1: Simple unit tests
echo "┌─────────────────────────────────────────────────────────────────────┐"
echo "│ Phase 1: Simple Unit Tests                                          │"
echo "└─────────────────────────────────────────────────────────────────────┘"
echo ""

if python3 "$SCRIPT_DIR/test_phase1_simple.py"; then
    echo "✓ Phase 1 simple tests passed"
else
    echo "✗ Phase 1 simple tests failed"
    ALL_SUCCESS=false
fi

echo ""
echo ""

# Phase 1: Full integration test
echo "┌─────────────────────────────────────────────────────────────────────┐"
echo "│ Phase 1: Full Integration Test (with SIGUSR1)                       │"
echo "└─────────────────────────────────────────────────────────────────────┘"
echo ""

if "$SCRIPT_DIR/test_phase1_migration.sh"; then
    echo "✓ Phase 1 integration test passed"
else
    echo "✗ Phase 1 integration test failed"
    ALL_SUCCESS=false
fi

echo ""
echo ""

# Phase 2: Checkpoint groups
echo "┌─────────────────────────────────────────────────────────────────────┐"
echo "│ Phase 2: Multi-Rank Checkpoint Groups                               │"
echo "└─────────────────────────────────────────────────────────────────────┘"
echo ""

if python3 "$SCRIPT_DIR/test_phase2_groups.py"; then
    echo "✓ Phase 2 tests passed"
else
    echo "✗ Phase 2 tests failed"
    ALL_SUCCESS=false
fi

echo ""
echo ""

# Final summary
echo "======================================================================"
if [ "$ALL_SUCCESS" = true ]; then
    echo "✓ ALL TESTS PASSED"
    echo "======================================================================"
    echo ""
    echo "Summary:"
    echo "  ✓ Phase 1 Simple Tests - PASSED"
    echo "  ✓ Phase 1 Integration Test - PASSED"
    echo "  ✓ Phase 2 Group Tests - PASSED"
    echo ""
    exit 0
else
    echo "✗ SOME TESTS FAILED"
    echo "======================================================================"
    echo ""
    echo "Please check the output above for details."
    echo ""
    exit 1
fi
