# Distributed Testing Guide

This guide explains how to run distributed tests for RDMA checkpoint migration with multiple GPUs/ranks.

## Overview

The distributed tests verify that:
- Multi-rank training can be checkpointed with DataLoader state
- Each rank maintains its portion of the dataset (via DistributedSampler)
- Checkpoint can be migrated across nodes
- Training continues seamlessly after migration with proper data distribution

## Prerequisites

```bash
# Install dependencies
pip install torchdata>=0.8.0

# For GPU testing, ensure CUDA is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# Verify multiple GPUs
python -c "import torch; print(f'GPU count: {torch.cuda.device_count()}')"
```

## Test Scripts

### 1. **Distributed Migration Source** (`test_distributed_migration_source.py`)
   - Trains model across multiple ranks using DistributedDataParallel (DDP)
   - Each rank processes its portion of data via DistributedSampler
   - Rank 0 aggregates state and sends checkpoint via RDMA
   - Saves verification file for destination to validate

### 2. **Distributed Migration Destination** (`test_distributed_migration_destination.py`)
   - Initializes distributed training environment
   - Rank 0 receives checkpoint from source via RDMA
   - All ranks load checkpoint and restore training state
   - Verifies parameters match source checksums
   - Continues training from exact position

### 3. **Launcher Script** (`run_distributed_test.sh`)
   - Convenience wrapper for running distributed tests
   - Handles torchrun invocation and environment setup

## Running Tests

### Quick Start (Same Machine, 2 GPUs)

**Terminal 1 - Start Destination:**
```bash
cd /path/to/rdma_writer

# Start destination with 2 processes
./examples/run_distributed_test.sh destination --nproc 2 --port 13338
```

**Terminal 2 - Run Source:**
```bash
cd /path/to/rdma_writer

# Run source sending to localhost
./examples/run_distributed_test.sh source localhost --nproc 2 --port 13338
```

### Cross-Machine Testing

**Machine 1 (Destination) - GPU Server:**
```bash
# Find your IP address
hostname -I

# Start destination (e.g., with 4 GPUs)
./examples/run_distributed_test.sh destination --nproc 4 --port 13337
```

**Machine 2 (Source) - GPU Server:**
```bash
# Send checkpoint to destination IP
./examples/run_distributed_test.sh source 192.0.2.100 --nproc 4 --port 13337
```

### Manual Invocation (Advanced)

If you prefer to run torchrun directly:

**Destination:**
```bash
torchrun \
    --standalone \
    --nproc_per_node=2 \
    examples/test_distributed_migration_destination.py \
    --port 13337 \
    --hidden-size 1024
```

**Source:**
```bash
torchrun \
    --standalone \
    --nproc_per_node=2 \
    examples/test_distributed_migration_source.py \
    <destination_host> \
    --port 13337 \
    --hidden-size 1024 \
    --training-steps 10
```

### CPU Testing

For testing without GPUs:

```bash
# Destination
./examples/run_distributed_test.sh destination --nproc 2 --port 13338 --device cpu

# Source
./examples/run_distributed_test.sh source localhost --nproc 2 --port 13338 --device cpu
```

## Options

### Launcher Script Options

- `--nproc N`: Number of processes/ranks (default: 2)
- `--port PORT`: Server port (default: 13337)
- `--device DEVICE`: Device type - `cuda` or `cpu` (default: cuda)
- `--hidden-size N`: Model hidden dimension (default: 1024)
- `--steps N`: Training steps before migration (default: 10)

### Example Configurations

**Large Model, 8 GPUs:**
```bash
./examples/run_distributed_test.sh destination --nproc 8 --hidden-size 4096
./examples/run_distributed_test.sh source <dest_ip> --nproc 8 --hidden-size 4096
```

**Quick Test, Small Model:**
```bash
./examples/run_distributed_test.sh destination --nproc 2 --hidden-size 512 --steps 5
./examples/run_distributed_test.sh source localhost --nproc 2 --hidden-size 512 --steps 5
```

## Expected Output

### Destination Terminal

```
======================================================================
DISTRIBUTED MIGRATION DESTINATION TEST
======================================================================
World size: 2
Device: cuda

[1/7] Starting CheckpointServer on port 13337...
  ✓ Server listening

[2/7] Model initialized
  Parameters: 21,769,728 (82.88 MB)
  ✓ Optimizer state initialized
  ✓ DataLoader created

[3/7] Waiting for checkpoint from source...
  (Run test_distributed_migration_source.py from source node)
  ✓ Checkpoint received in 125.3ms
  Checkpoint ID: ckpt_1736467200_abc123
  Tensors: 36
  Size: 82.91 MB

[4/7] Loading checkpoint on all ranks...
  ✓ Rank 0 loaded checkpoint
  ✓ Checkpoint loaded on all ranks in 18.7ms
  ✓ Resumed: epoch=0, step=10, samples=320
  Source world_size: 2

[5/7] Loading verification file...
  ✓ Loaded 24 expected checksums
  Expected checkpoint ID: ckpt_1736467200_abc123

[6/7] Verifying training state...
  ✓ Training state verified:
    Epoch: 0
    Global step: 10
    Samples processed: 320

[7/7] Verifying loaded parameters...
  Verification took 12.3ms

======================================================================
✓✓✓ DISTRIBUTED TEST PASSED ✓✓✓
======================================================================
All 24 parameters verified successfully!
Checkpoint loaded correctly in 18.7ms
Distributed setup: 2 ranks

Continuing training from migrated state...
  Step 11: loss = 0.123456
  Step 12: loss = 0.123123
  Step 13: loss = 0.122890

✓ Migration complete! Distributed training continuing seamlessly.
```

### Source Terminal

```
======================================================================
DISTRIBUTED MIGRATION SOURCE TEST
======================================================================
World size: 2
Device: cuda

[1/5] Model initialized
  Parameters: 21,769,728 (82.88 MB)
  ✓ DataLoader created
    Total samples: 1000
    Samples per rank: 500
    Batch size: 32

[2/5] Training for 10 steps...
  Step 1: loss = 0.567890, samples = 32 (rank 0)
  Step 6: loss = 0.345678, samples = 192 (rank 0)
  Step 10: loss = 0.123456, samples = 320 (rank 0)

[3/5] Training complete
  Training state per rank:
    Rank 0: epoch=0, step=10, samples=320
    Rank 1: epoch=0, step=10, samples=320

[4/5] Preparing checkpoint...
  Computing checksums...
  ✓ Computed 24 checksums in 8.5ms

[5/5] Sending checkpoint to localhost:13337...
  ✓ Checkpoint sent in 248.2ms
  Checkpoint ID: ckpt_1736467200_abc123
  Saving verification file...
  ✓ Verification file saved: checkpoint_verification_distributed.json

======================================================================
DISTRIBUTED SOURCE TEST COMPLETE
======================================================================
Checkpoint ID: ckpt_1736467200_abc123
Transfer time: 248.2ms
World size: 2
Verification file: checkpoint_verification_distributed.json

Next: Run test_distributed_migration_destination.py to verify loading
```

## Troubleshooting

### Issue: "Connection refused" or "Address already in use"

**Solution:** Check port availability and firewall settings
```bash
# Check if port is in use
netstat -tulpn | grep 13337

# Kill process using port
kill -9 <PID>

# Try different port
./examples/run_distributed_test.sh destination --port 13338
```

### Issue: "CUDA out of memory"

**Solution:** Reduce model size or batch size
```bash
./examples/run_distributed_test.sh source localhost --hidden-size 512
```

### Issue: "NCCL error" or "Backend initialization failed"

**Solution:** Check CUDA/NCCL installation and GPU availability
```bash
# Verify GPUs are visible
nvidia-smi

# Test NCCL
python -c "import torch; torch.cuda.nccl.is_available()"

# Use gloo backend for CPU
./examples/run_distributed_test.sh destination --device cpu
```

### Issue: Ranks hanging at barrier

**Solution:** Ensure all ranks start successfully
- Check logs from all ranks (look for error messages)
- Verify same world_size across source and destination
- Ensure network connectivity between nodes

### Issue: "Checkpoint ID mismatch"

**Solution:** Clean up old verification files
```bash
rm checkpoint_verification_distributed.json
# Run tests again
```

## Architecture Notes

### Data Parallelism with DistributedSampler

Each rank processes a different portion of the dataset:
- Rank 0: samples [0, 500)
- Rank 1: samples [500, 1000)

The DistributedSampler ensures no overlap and proper shuffling across epochs.

### Checkpoint Structure

The checkpoint includes:
- **model**: Full model state (same across ranks for DDP)
- **optimizer**: Per-rank optimizer state
- **dataloader**: StatefulDataLoader state (includes sampler epoch)
- **training_state**: Global step, epoch, samples processed
- **rng_state**: RNG states for reproducibility
- **distributed**: World size and backend info

### Migration Flow

1. **Source ranks train** with distributed data
2. **Rank 0 aggregates** training state from all ranks
3. **Rank 0 sends** checkpoint via RDMA
4. **Destination rank 0 receives** checkpoint
5. **All destination ranks load** checkpoint (from rank 0's copy)
6. **Training continues** seamlessly with restored state

## Performance Metrics

Typical performance for 2-rank setup with ~83MB checkpoint:
- RDMA transfer: ~250ms (rank 0 → destination rank 0)
- Local load: ~20ms per rank
- Total migration time: ~270ms
- No training interruption for destination ranks

## Next Steps

After successful distributed tests:
1. Test with larger models (increase `--hidden-size`)
2. Test with more ranks (increase `--nproc`)
3. Test cross-machine migration
4. Integrate with your training pipeline
5. Add FSDP support for sharded checkpoints (future work)

## Related Files

- `distributed_utils.py` - Helper functions for distributed setup
- `test_distributed_migration_source.py` - Source node test script
- `test_distributed_migration_destination.py` - Destination node test script
- `run_distributed_test.sh` - Convenience launcher
- `README.md` - Main project documentation
