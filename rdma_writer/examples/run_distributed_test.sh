#!/bin/bash
#
# Launcher script for distributed migration tests.
#
# This script helps run distributed tests with proper environment setup.
#
# Usage:
#   # Run destination (terminal 1)
#   ./run_distributed_test.sh destination --nproc 2 --port 13338
#
#   # Run source (terminal 2)
#   ./run_distributed_test.sh source localhost --nproc 2 --port 13338
#

set -e

# Default values
NPROC=2
PORT=13337
DEVICE="cuda"

# Parse command
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 {source|destination} [destination_host] [options]"
    echo ""
    echo "Options:"
    echo "  --nproc N         Number of processes per node (default: 2)"
    echo "  --port PORT       Server port (default: 13337)"
    echo "  --device DEVICE   Device to use: cuda or cpu (default: cuda)"
    echo "  --hidden-size N   Model hidden size (default: 1024)"
    echo "  --steps N         Training steps (default: 10)"
    echo ""
    echo "Examples:"
    echo "  # Terminal 1 - Start destination with 2 GPUs"
    echo "  $0 destination --nproc 2 --port 13338"
    echo ""
    echo "  # Terminal 2 - Run source from another machine/terminal"
    echo "  $0 source <destination_ip> --nproc 2 --port 13338"
    exit 1
fi

MODE=$1
shift

# If source mode, next arg should be destination host
DEST_HOST=""
if [ "$MODE" = "source" ]; then
    if [ "$#" -lt 1 ]; then
        echo "Error: source mode requires destination host"
        echo "Usage: $0 source <destination_host> [options]"
        exit 1
    fi
    DEST_HOST=$1
    shift
fi

# Parse remaining options
EXTRA_ARGS=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --nproc)
            NPROC=$2
            shift 2
            ;;
        --port)
            PORT=$2
            EXTRA_ARGS="$EXTRA_ARGS --port $2"
            shift 2
            ;;
        --device)
            DEVICE=$2
            shift 2
            ;;
        --hidden-size)
            EXTRA_ARGS="$EXTRA_ARGS --hidden-size $2"
            shift 2
            ;;
        --steps)
            EXTRA_ARGS="$EXTRA_ARGS --training-steps $2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Set CUDA devices based on nproc
if [ "$DEVICE" = "cuda" ]; then
    # Create comma-separated list: 0,1,2,... up to NPROC-1
    CUDA_DEVICES=$(seq -s, 0 $((NPROC-1)))
    export CUDA_VISIBLE_DEVICES=$CUDA_DEVICES
    echo "Using CUDA devices: $CUDA_VISIBLE_DEVICES"
fi

# Run appropriate test
if [ "$MODE" = "destination" ]; then
    echo "Starting distributed migration destination test..."
    echo "  Processes: $NPROC"
    echo "  Port: $PORT"
    echo "  Device: $DEVICE"
    echo ""

    torchrun \
        --standalone \
        --nproc_per_node=$NPROC \
        examples/test_distributed_migration_destination.py \
        $EXTRA_ARGS

elif [ "$MODE" = "source" ]; then
    echo "Starting distributed migration source test..."
    echo "  Destination: $DEST_HOST:$PORT"
    echo "  Processes: $NPROC"
    echo "  Device: $DEVICE"
    echo ""

    torchrun \
        --standalone \
        --nproc_per_node=$NPROC \
        examples/test_distributed_migration_source.py \
        $DEST_HOST \
        $EXTRA_ARGS

else
    echo "Error: Unknown mode '$MODE'"
    echo "Valid modes: source, destination"
    exit 1
fi
