# Elastic Migration Tests

This directory contains test scripts for validating Phase 1 and Phase 2 of the PyTorch Elastic integration.

## Architecture

The RDMA checkpoint system uses a dual-channel architecture:

| Channel | Port | Purpose |
|---------|------|---------|
| **TCP** | RDMA_PORT + 1 | Control messages (BEGIN_CHECKPOINT, MR_INFO, ACK, etc.) |
| **RDMA Write** | RDMA_PORT | Bulk tensor data transfer (one-sided, no server CQ polling) |

This design ensures truly async control message handling while maximizing bulk data throughput.

## Prerequisites

Make sure you have the required dependencies installed:

```bash
pip install torch pyverbs  # pyverbs from rdma-core
```

## Phase 1 Tests: Single-Worker Migration

Phase 1 implements the MVP for elastic migration with signal-based triggering.

### Option 1: Simple Unit Tests (Recommended First)

The simple test validates core functionality without external processes:

```bash
python3 tests/test_phase1_simple.py
```

**What it tests:**
- `MigrationConfig` parsing from JSON
- `MigrationSignalHandler` signal processing
- `ElasticMigrationCoordinator` migration execution
- End-to-end checkpoint save/transfer/load

**Expected output:**
```
Test 1: Signal Handler Configuration Parsing
✓ TEST 1 PASSED

Test 2: End-to-End Migration Flow
✓ TEST 2 PASSED

Test 3: ElasticMigrationCoordinator
✓ TEST 3 PASSED

ALL PHASE 1 SIMPLE TESTS PASSED ✓
```

### Option 2: Full Integration Test

The full integration test uses the actual `elastic_migration_mvp.py` example with signal triggering:

```bash
./tests/test_phase1_migration.sh
```

**What it tests:**
- Destination server startup and waiting
- Source worker training loop
- SIGUSR1 signal trigger with JSON config
- Checkpoint transfer over RDMA
- Destination continues training from checkpoint

**Expected output:**
```
[Step 1/5] Starting destination server...
[Step 2/5] Starting source training worker...
[Step 3/5] Letting source train for 5 seconds...
[Step 4/5] Triggering migration with SIGUSR1...
[Step 5/5] Waiting for migration to complete...

✓ PHASE 1 TEST PASSED
  - Source triggered migration successfully
  - Destination received checkpoint
  - Destination continued training
```

**Manual testing:**

You can also run the example manually in separate terminals:

```bash
# Terminal 1 - Destination
python examples/elastic_migration_mvp.py --mode destination --port 13337

# Terminal 2 - Source
python examples/elastic_migration_mvp.py --mode source

# Terminal 3 - Trigger migration
PID=$(pgrep -f "elastic_migration_mvp.py --mode source")
echo '{"destination_host": "localhost", "destination_port": 13337}' > /tmp/migration_config_${PID}.json
kill -SIGUSR1 $PID
```

## Phase 2 Tests: Multi-Rank Checkpoint Groups

Phase 2 implements checkpoint groups for multi-worker/FSDP scenarios.

### Run Phase 2 Tests

```bash
python3 tests/test_phase2_groups.py
```

**What it tests:**
- Multiple ranks saving to a checkpoint group
- Server aggregating shards from all ranks
- Group completion detection
- Loading individual shards from a group
- Checkpoint data integrity across ranks

**Expected output:**
```
Phase 2 Test: Multi-Rank Checkpoint Groups
Configuration:
  World size: 3
  Group ID: test_group_...

[1/5] Starting checkpoint server...
[2/5] Simulating 3 ranks saving checkpoints...
  [Rank 0] ✓ Checkpoint saved
  [Rank 1] ✓ Checkpoint saved
  [Rank 2] ✓ Checkpoint saved
[3/5] Waiting for checkpoint group to complete...
  ✓ Checkpoint group complete
[4/5] Verifying checkpoint group metadata...
  ✓ Group has 3 shards
[5/5] Loading and verifying all 3 shards...
  ✓ All 3 shards loaded and verified

✓ PHASE 2 TEST PASSED

Additional Test: Group Completion Detection
[1/3] Saving shard 0 (incomplete group)...
  ✓ Group correctly in pending state (1/2 shards)
[2/3] Saving shard 1 (completing group)...
  ✓ Group correctly marked as complete with 2 shards

✓ GROUP COMPLETION DETECTION TEST PASSED

ALL PHASE 2 TESTS PASSED ✓
```

## Test Structure

### Phase 1 Files

- `test_phase1_simple.py` - Unit tests for Phase 1 components
- `test_phase1_migration.sh` - Full integration test with signal triggering
- `../examples/elastic_migration_mvp.py` - Example script used by integration test

### Phase 2 Files

- `test_phase2_groups.py` - Checkpoint group tests (multi-rank scenarios)

### Phase 3 Files (FSDP Support)

- `test_fsdp_elastic.sh` - FSDP elastic migration test (requires GPUs)
- `test_fsdp_dcp.py` - DCP format compatibility tests
- `../examples/fsdp_elastic_migration.py` - FSDP training with elastic migration

### Live Migration Files (FSDP without full restart)

- `test_live_migration.py` - Unit tests for live migration utilities
- `../examples/fsdp_live_migration.py` - Full 3-server live migration example
- `migration/` - Shell scripts for running 3-server A→C migration tests

### Other Test Files

- `test_protocol.py` - Protocol message validation tests
- `run_all_tests.sh` - Run complete Phase 1 and Phase 2 test suite

## Phase 3 Tests: FSDP Elastic Migration

Phase 3 implements full FSDP (Fully Sharded Data Parallel) support with elastic migration using torchrun.

### Requirements

- **CUDA GPUs**: FSDP with NCCL backend requires GPUs (CPU-only testing not supported)
- **Multiple servers**: For realistic testing, run on 2+ GPU servers
- **torchrun**: Part of PyTorch distributed

### Run Phase 3 Tests

**Note**: This test requires at least 1 GPU. For multi-server testing, see the Cross-Server Testing section.

```bash
# Requires GPUs - will not work on CPU-only machines
./tests/test_fsdp_elastic.sh
```

**What it tests:**
- FSDP model initialization and sharding
- Signal-based migration trigger in FSDP context
- Elastic restart with torchrun
- Multi-rank coordination

### Manual FSDP Migration Test

For cross-server FSDP testing:

```bash
# Step 1: Start checkpoint server (on a dedicated server or one of the training servers)
python3 -m src.rdma_checkpoint.server --port 13337

# Step 2: Server A - Start rank 0
CHECKPOINT_SERVER=<SERVER_IP>:13337 torchrun \
    --nnodes=2 --nproc_per_node=1 \
    --rdzv_backend=c10d --rdzv_endpoint=<RDZV_HOST>:29500 \
    --rdzv_id=fsdp_job_001 \
    --max_restarts=3 \
    examples/fsdp_elastic_migration.py

# Step 3: Server B - Start rank 1
CHECKPOINT_SERVER=<SERVER_IP>:13337 torchrun \
    --nnodes=2 --nproc_per_node=1 \
    --rdzv_backend=c10d --rdzv_endpoint=<RDZV_HOST>:29500 \
    --rdzv_id=fsdp_job_001 \
    --max_restarts=3 \
    examples/fsdp_elastic_migration.py

# Step 4: Let training run, then trigger migration on Server A
./tests/trigger_migration.sh <RANK0_PID> <SERVER_IP> 13337

# Step 5: Server C - Join to replace Server A
CHECKPOINT_SERVER=<SERVER_IP>:13337 torchrun \
    --nnodes=2 --nproc_per_node=1 \
    --rdzv_backend=c10d --rdzv_endpoint=<RDZV_HOST>:29500 \
    --rdzv_id=fsdp_job_001 \
    --max_restarts=3 \
    examples/fsdp_elastic_migration.py
```

**Expected behavior:**
- Servers A & B train together with FSDP (2 ranks)
- When migration triggered on A: checkpoint saved and A exits
- Elastic agent detects exit and triggers re-rendezvous
- Servers B & C (or A & B after restart) continue training
- Checkpoint loading restores training state

## Live Migration Tests (3-Server A→C while B Stays Running)

Live migration allows Server A to migrate to Server C **without** Server B restarting. This is more efficient than full elastic restart for single-worker replacement.

### Run Unit Tests

```bash
python3 tests/test_live_migration.py
```

**What it tests:**
- `FSDPStateManager`: FSDP model unwrap/rewrap
- `ExternalBarrier`: TCPStore-based coordination
- `LiveMigrationCoordinator`: Migration orchestration

### Run Full 3-Server Test

See `tests/migration/README.md` for detailed instructions.

**Quick start (single node):**
```bash
./tests/migration/run_full_test.sh auto
```

**Manual 3-terminal test:**
```bash
# Terminal 1: Server A (rank 0, will migrate)
./tests/migration/run_server_a.sh

# Terminal 2: Server B (rank 1, stays running)
./tests/migration/run_server_b.sh

# Terminal 3: Server C (replacement for A)
./tests/migration/run_server_c.sh

# Terminal 4: Trigger migration
./tests/migration/trigger_migration.sh <A_PID> localhost 13337
```

## Common Issues

### pyverbs Not Found

If you get `ModuleNotFoundError: No module named 'pyverbs'`:

```bash
# Install pyverbs (from rdma-core)
pip install pyverbs

# Or install rdma-core system package
apt install rdma-core python3-pyverbs
```

### Port Already in Use

If tests fail with "Address already in use":

```bash
# Find and kill processes using the port
lsof -ti:13337 | xargs kill -9
lsof -ti:13338 | xargs kill -9
lsof -ti:13339 | xargs kill -9
lsof -ti:13340 | xargs kill -9
```

### Signal Test Hangs

If the signal-based test hangs:

1. Check that the config file was created correctly
2. Verify the PID is correct
3. Make sure SIGUSR1 is not being blocked
4. Check logs in `/tmp/test_source.log` and `/tmp/test_destination.log`

### FSDP Requires GPU

If you get `RuntimeError: An FSDP-managed module unexpectedly has parameters on cpu`:

This is expected - FSDP with NCCL backend requires CUDA GPUs. Solutions:

1. **Run on GPU servers**: FSDP tests must run on machines with CUDA GPUs
2. **Use Phase 1 tests instead**: For CPU-only testing, use `test_phase1_simple.py` or `test_phase1_migration.sh`
3. **Check GPU availability**: Verify with `nvidia-smi` or `torch.cuda.is_available()`

FSDP is designed for distributed GPU training and does not support CPU-only mode with NCCL backend.

## Understanding the Tests

### Phase 1: Signal-Based Migration Flow

1. **Destination** starts `CheckpointServer` and waits
2. **Source** trains with `ElasticMigrationCoordinator`
3. **External trigger** sends SIGUSR1 with config file
4. **Source** detects signal, saves checkpoint via RDMA, exits
5. **Destination** receives checkpoint, loads it, continues training

### Phase 2: Checkpoint Group Flow

1. **Server** starts and creates group on first shard
2. **Multiple ranks** save checkpoints with same `group_id`
3. **Server** aggregates shards and marks group complete
4. **Reader** loads specific rank's shard from group
5. **Verification** ensures all shards are correct

### Phase 3: FSDP Elastic Migration Flow

1. **Setup**: All workers start with torchrun (elastic agent manages processes)
2. **Normal Training**: Workers train with FSDP, sharding model across ranks
3. **Periodic Checkpoints**: Each rank saves checkpoints to central RDMA server
4. **Migration Trigger**: SIGUSR1 sent to migrating worker
5. **Checkpoint & Exit**: Worker saves final checkpoint and exits
6. **Elastic Restart**: Elastic agent detects exit and triggers re-rendezvous
7. **All Workers Restart**: All workers restart and load from checkpoint
8. **Resume Training**: New worker group continues from saved state

Key difference from Phase 1: Uses torchrun's elastic restart mechanism instead of destination waiting mode.

## Next Steps

After validating Phase 1, 2, and 3:

1. **DCP Resharding**: Verify distributed checkpoint resharding with RDMA reader
2. **Optimizer State**: Ensure optimizer state is correctly preserved
3. **Production Hardening**: Error handling, monitoring, health checks
4. **Performance Tuning**: Benchmark and optimize checkpoint transfer

## Cross-Server Testing

To test across two actual servers (e.g., Server A and Server C):

**Quick Start:** See `tests/QUICK_START.md` for a 3-step guide

**Full Guide:** See `tests/CROSS_SERVER_TESTING.md` for detailed instructions

**TL;DR:**
```bash
# Server C (Destination)
./tests/run_destination.sh 13337

# Server A (Source)
./tests/run_source.sh

# Trigger migration
./tests/trigger_migration.sh <SOURCE_PID> <SERVER_C_IP> 13337
```

This works exactly like the earlier client/server migration test, but with signal-based triggering for elastic training scenarios.

## Questions?

Check the main plan at: `~/.claude/plans/sharded-drifting-hippo.md`
