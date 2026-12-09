# Live Migration Test Scripts

This directory contains test scripts for the 3-server (A, B, C) live migration configuration.

## Overview

The live migration system allows **Server A** (rank 0) to migrate to **Server C** while **Server B** (rank 1) continues running without interruption.

### Architecture

```
Initial State:
  Server A (Rank 0) ──┐
                      ├─── Training together
  Server B (Rank 1) ──┘

Migration Trigger:
  Server A ──► Checkpoints state
            └─► Sends via RDMA to Server C

  Server B ──► Waits at barrier

Final State:
  Server A ──► Exits

  Server B (Rank 1) ──┐
                      ├─── Training continues
  Server C (Rank 0) ──┘
```

## Files

| File | Description |
|------|-------------|
| `run_server_a.sh` | Start Server A as rank 0 (migrating worker) |
| `run_server_b.sh` | Start Server B as rank 1 (staying worker) |
| `run_server_c.sh` | Start Server C as replacement worker |
| `trigger_migration.sh` | Send migration signal to Server A |
| `run_full_test.sh` | Automated single-node test |

## Quick Start - Single Node Testing

The easiest way to test on a single machine:

```bash
# Show instructions
./tests/migration/run_full_test.sh help

# Run automated test (all in background)
./tests/migration/run_full_test.sh auto

# Monitor logs
tail -f /tmp/migration_test_a.log  # Server A
tail -f /tmp/migration_test_b.log  # Server B
tail -f /tmp/migration_test_c.log  # Server C
```

## Manual Testing - Single Node

Open 4 terminal windows and run these commands:

### Terminal 1: Server A (Rank 0)

```bash
export MASTER_ADDR=localhost
export B_HOST=localhost
./tests/migration/run_server_a.sh
```

### Terminal 2: Server B (Rank 1)

```bash
export MASTER_ADDR=localhost
export B_HOST=localhost
./tests/migration/run_server_b.sh
```

### Terminal 3: Server C (Replacement)

```bash
export B_HOST=localhost
./tests/migration/run_server_c.sh
```

### Terminal 4: Trigger Migration

Wait for training to start (you'll see logs in Terminal 1 & 2), then:

```bash
# Find the rank 0 process
PID=$(pgrep -f 'torchrun.*node_rank.*0' | head -1)

# Or manually:
# ps aux | grep fsdp_live_migration

# Trigger migration
./tests/migration/trigger_migration.sh $PID localhost 13337
```

## Multi-Node Testing

For testing across multiple physical servers:

### Prerequisites

1. SSH access to all servers
2. Same codebase on all servers
3. Network connectivity between servers

### Server A

```bash
export MASTER_ADDR=<SERVER_B_IP>  # Server B will be the rendezvous endpoint
export B_HOST=<SERVER_B_IP>
./tests/migration/run_server_a.sh
```

### Server B

```bash
export MASTER_ADDR=<SERVER_B_IP>  # Use own IP as master
export B_HOST=<SERVER_B_IP>
./tests/migration/run_server_b.sh
```

### Server C

```bash
export B_HOST=<SERVER_B_IP>
export CHECKPOINT_PORT=13337
./tests/migration/run_server_c.sh
```

### Trigger from any server

```bash
# SSH to Server A
ssh <SERVER_A_IP>

# Find the rank 0 process
PID=$(pgrep -f 'torchrun.*node_rank.*0' | head -1)

# Trigger migration (C's IP and port)
./tests/migration/trigger_migration.sh $PID <SERVER_C_IP> 13337
```

## Configuration

All scripts support environment variables for configuration:

### Common Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MASTER_ADDR` | `localhost` | Master node for torchrun rendezvous |
| `MASTER_PORT` | `29500` | Master port for torchrun |
| `B_HOST` | `localhost` | Server B hostname for migration coordination |
| `RENDEZVOUS_PORT` | `29501` | Port for ExternalBarrier coordination |
| `NCCL_PORT` | `29600` | Port for NCCL init |

### Server C Specific

| Variable | Default | Description |
|----------|---------|-------------|
| `CHECKPOINT_PORT` | `13337` | Port for receiving checkpoint data |

## Expected Behavior

1. **Initial Training**: Servers A and B start training together
   - Both print training progress
   - Loss should decrease over iterations

2. **Migration Signal**: When trigger script is run
   - Server A receives SIGUSR1
   - Server A starts checkpointing process

3. **Checkpoint Transfer**:
   - Server A saves full state (model, optimizer, dataloader, RNG)
   - Server A sends checkpoint to Server C via RDMA
   - Server B waits at ExternalBarrier

4. **Handoff**:
   - Server C receives checkpoint
   - Server C loads state and joins training
   - Server A exits gracefully

5. **Continued Training**:
   - Server B and C form new process group
   - Training continues from the same step
   - Loss should continue decreasing without jump

## Troubleshooting

### "Process not found" error

Make sure training has started before triggering migration. Check logs:
- Server A should print "Starting training..."
- Server B should print "Starting training..."

### "Port already in use" errors

Change the ports:
```bash
export MASTER_PORT=29600
export RENDEZVOUS_PORT=29601
export NCCL_PORT=29700
```

### Servers can't connect

Check firewall rules:
```bash
# Allow ports on Server B
sudo ufw allow 29500  # Master port
sudo ufw allow 29501  # Rendezvous port
sudo ufw allow 29600  # NCCL port

# Allow checkpoint port on Server C
sudo ufw allow 13337
```

### NCCL timeouts

Increase timeout:
```bash
export NCCL_TIMEOUT=600  # 10 minutes
```

### "TCPStore timeout" errors

This usually means:
- Server B is not reachable at `$B_HOST`
- Ports are blocked by firewall
- Wrong hostname/IP specified

## Logs

### Single-node automated test
Logs are written to `/tmp/migration_test_*.log`:
- `/tmp/migration_test_a.log` - Server A
- `/tmp/migration_test_b.log` - Server B
- `/tmp/migration_test_c.log` - Server C

### Manual testing
Logs appear in the terminal where each script was run.

### Key log messages to look for

**Server A (before migration):**
```
Starting training...
Step 0, Loss: X.XXX
Step 1, Loss: X.XXX
...
```

**Server A (during migration):**
```
Migration signal received!
Creating checkpoint...
Sending checkpoint to <C_HOST>:<C_PORT>
Checkpoint sent successfully
Exiting after migration
```

**Server B (during migration):**
```
Waiting for migration handoff at barrier...
All workers ready, reforming process group
Continuing training
Step N, Loss: X.XXX
```

**Server C:**
```
Waiting for checkpoint...
Checkpoint received!
Loading state...
Joining training
Step N, Loss: X.XXX
```

## Implementation Details

### Migration Flow

1. **Signal Handler**: Server A has SIGUSR1 handler
2. **Checkpoint Creation**: Uses `SimpleMigrationCoordinator.create_full_checkpoint()`
   - Model state (FSDP sharded)
   - Optimizer state (Adam/SGD momentum)
   - Dataloader state (sampler position)
   - RNG state (torch, numpy, python)
3. **RDMA Transfer**: Checkpoint sent via RDMA to Server C
4. **Barrier Sync**: ExternalBarrier (TCPStore) coordinates B+C
5. **Process Group Destroy**: Old process group destroyed
6. **Process Group Reinit**: New process group formed with B+C
7. **State Restore**: Server C loads checkpoint via `restore_from_checkpoint()`

### State Preservation

All training state is preserved across migration:
- ✓ Model parameters (weights, biases)
- ✓ Optimizer state (momentum buffers, Adam second moments)
- ✓ Learning rate scheduler state
- ✓ Dataloader iterator position
- ✓ RNG states (reproducibility)
- ✓ Training step counter

## Related Files

- `examples/fsdp_live_migration.py` - Main FSDP training script with migration support
- `examples/ddp_live_migration.py` - DDP version (simpler, non-sharded)
- `src/rdma_checkpoint/live_migration.py` - Migration coordinator implementation
- `src/rdma_checkpoint/writer.py` - RDMA checkpoint writer

## Testing Checklist

- [ ] Single-node test runs without errors
- [ ] Server A exits after migration
- [ ] Server B continues running
- [ ] Server C joins and continues training
- [ ] Loss continues from correct value (no jump)
- [ ] Training step counter preserved
- [ ] Multi-node test works across physical servers
