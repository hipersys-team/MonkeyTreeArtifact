# Cross-Server Elastic Migration Testing

This guide shows how to test elastic migration across two separate servers using RDMA.

## Quick Start (3 Steps)

### Server C (Destination)
```bash
# Terminal 1 on Server C
cd /path/to/rdma_writer
./tests/run_destination.sh 13337
```

### Server A (Source)
```bash
# Terminal 2 on Server A
cd /path/to/rdma_writer
./tests/run_source.sh
# Note the PID shown in the output
```

### Trigger Migration
```bash
# Terminal 3 (on Server A or any server with access)
cd /path/to/rdma_writer
./tests/trigger_migration.sh <SOURCE_PID> <SERVER_C_IP> 13337
```

That's it! The migration will execute and you'll see:
- Source saves checkpoint and exits
- Destination receives checkpoint and continues training

## Detailed Instructions

### Prerequisites

Both servers need:
- UCX/RDMA configured and working
- Python 3.8+
- PyTorch installed
- This project installed

Verify RDMA connectivity between servers first:
```bash
# On Server C
ucx_info -d

# On Server A
ucx_perftest <SERVER_C_IP>
```

### Step 1: Start Destination (Server C)

On the destination server, run:

```bash
cd /path/to/rdma_writer
./tests/run_destination.sh 13337
```

**What this does:**
- Starts CheckpointServer on port 13337
- Initializes a model (ready to load checkpoint)
- Waits for checkpoint to arrive (5 minute timeout)
- Once received, loads checkpoint and continues training

**Output:**
```
======================================================================
Elastic Migration - DESTINATION SERVER
======================================================================

Configuration:
  Port: 13337
  Timeout: 300s
  Continue steps after migration: 20

Waiting for checkpoint from source server...
======================================================================

[1/5] Starting CheckpointServer on port 13337...
  ✓ Server listening on 0.0.0.0:13337
  Waiting for checkpoint from source...
```

Leave this running and move to the source server.

### Step 2: Start Source (Server A)

On the source server, run:

```bash
cd /path/to/rdma_writer
./tests/run_source.sh
```

**What this does:**
- Starts training loop with a simple model
- Installs SIGUSR1 signal handler
- Trains continuously until migration is triggered
- Shows PID for triggering migration

**Output:**
```
======================================================================
Elastic Migration - SOURCE SERVER
======================================================================

Configuration:
  Process PID: 12345

Starting training...

To trigger migration, run (on this server or another terminal):
  ./tests/trigger_migration.sh 12345 <DEST_HOST> <DEST_PORT>

Example:
  ./tests/trigger_migration.sh 12345 192.0.2.14 13337
======================================================================

[1/4] Initializing model...
[2/4] Installing migration signal handler...
[3/4] Starting training...
  Step 10: loss = 0.123456, samples = 320
  Step 20: loss = 0.098765, samples = 640
  ...
```

**Note the PID** (12345 in this example) - you'll need it for step 3.

### Step 3: Trigger Migration

After the source has trained for a bit (10-30 seconds), trigger migration:

**Option A: Using the trigger script (easiest)**

```bash
# Can run on Server A, Server C, or any server with access to Server A
./tests/trigger_migration.sh <SOURCE_PID> <SERVER_C_IP> 13337
```

Example:
```bash
./tests/trigger_migration.sh 12345 192.0.2.3 13337
```

**Option B: Manual trigger**

```bash
# On Server A (or any server with access to the source process)
echo '{"destination_host": "192.0.2.3", "destination_port": 13337}' > /tmp/migration_config_12345.json
kill -SIGUSR1 12345
```

**Option C: Find PID automatically**

```bash
# On Server A
SOURCE_PID=$(pgrep -f "elastic_migration_mvp.py --mode source")
./tests/trigger_migration.sh $SOURCE_PID <SERVER_C_IP> 13337
```

### Step 4: Observe Migration

Once triggered, you'll see:

**On Source (Server A):**
```
[4/4] Migration triggered!
  Destination: 192.0.2.3:13337
  Saving checkpoint...
  ✓ Checkpoint sent successfully

======================================================================
MIGRATION COMPLETE
======================================================================
Source worker exiting. Destination will continue training.
```

**On Destination (Server C):**
```
[3/5] Waiting for checkpoint (timeout=300s)...
  ✓ Received checkpoint: ckpt_1234567890123

[4/5] Loading checkpoint...
  ✓ Checkpoint loaded
  ✓ Resumed at: step=45, epoch=0, samples=1440

[5/5] Continuing training for 20 steps...
  Step 46: loss = 0.087654, samples = 1472
  Step 47: loss = 0.083210, samples = 1504
  ...
  Step 65: loss = 0.045678, samples = 2080

======================================================================
DESTINATION COMPLETE
======================================================================
Final state: step=65, epoch=0, samples=2080
```

## Testing Multi-Rank (Phase 2)

For testing checkpoint groups with multiple ranks:

### Option 1: Multiple processes on same source server

```bash
# Server C - Destination
./tests/run_destination.sh 13337

# Server A - Rank 0
python3 examples/elastic_migration_mvp.py --mode source &
RANK0_PID=$!

# Server A - Rank 1
python3 examples/elastic_migration_mvp.py --mode source &
RANK1_PID=$!

# Trigger both
./tests/trigger_migration.sh $RANK0_PID <SERVER_C_IP> 13337
./tests/trigger_migration.sh $RANK1_PID <SERVER_C_IP> 13338
```

### Option 2: Two source servers (Server A and Server B)

```bash
# Server C - Destination
./tests/run_destination.sh 13337

# Server A - Rank 0
./tests/run_source.sh

# Server B - Rank 1
./tests/run_source.sh

# Trigger from either server or a third machine
./tests/trigger_migration.sh <RANK0_PID> <SERVER_C_IP> 13337
./tests/trigger_migration.sh <RANK1_PID> <SERVER_C_IP> 13338
```

## Troubleshooting

### "Connection refused" on source

**Problem:** Source can't connect to destination.

**Solutions:**
1. Verify destination is running: `netstat -tuln | grep 13337`
2. Check firewall: `sudo iptables -L | grep 13337`
3. Test connectivity: `telnet <SERVER_C_IP> 13337`
4. Verify RDMA: `ucx_perftest <SERVER_C_IP>`

### "No checkpoints available" on destination

**Problem:** Destination times out waiting for checkpoint.

**Solutions:**
1. Verify source PID is correct: `ps -p <PID>`
2. Check config file exists: `cat /tmp/migration_config_<PID>.json`
3. Check source received signal: Look for "Migration triggered!" in source output
4. Check network connectivity between servers
5. Increase timeout: `./tests/run_destination.sh 13337` (default is 300s)

### "Process not found" when triggering

**Problem:** Can't find source PID.

**Solutions:**
1. Find PID: `pgrep -f "elastic_migration_mvp.py --mode source"`
2. Check process is running: `ps aux | grep elastic_migration`
3. Make sure you're on the correct server (Server A, where source is running)

### Signal not received

**Problem:** Source doesn't respond to SIGUSR1.

**Solutions:**
1. Verify signal sent: `kill -0 <PID>` (should succeed)
2. Check config file: `cat /tmp/migration_config_<PID>.json`
3. Try manual trigger: `kill -SIGUSR1 <PID>`
4. Check source logs for "Migration signal handler installed"

### UCX errors

**Problem:** UCX initialization or transfer errors.

**Solutions:**
1. Check UCX installation: `ucx_info -d`
2. Verify RDMA devices: `ibstat` or `ibv_devices`
3. Test UCX between servers: `ucx_perftest <SERVER_C_IP>`
4. Check UCX transport: Set `UCX_TLS=rc,cuda_copy,cuda_ipc` if using GPUs
5. Check nvidia-peermem: `lsmod | grep nvidia_peermem` (for GPUDirect RDMA)

## Comparison with Earlier Migration Test

The elastic migration test is similar to the earlier client/server test, but with these key differences:

| Feature | Earlier Test | Elastic Migration |
|---------|-------------|-------------------|
| **Trigger** | Automatic on script start | Signal-based (SIGUSR1) |
| **Training** | Single checkpoint write | Continuous training until signal |
| **Exit behavior** | Clean exit after write | Exit triggers elastic restart |
| **Use case** | Manual checkpoint save | Live worker migration |
| **Configuration** | Command-line args | JSON config file + signal |

## Expected Performance

For a ~300MB checkpoint over RDMA:
- **Connection setup:** < 100ms
- **Checkpoint save:** 200-500ms (GPU memory → RDMA)
- **Network transfer:** 50-200ms (depends on RDMA bandwidth)
- **Checkpoint load:** 100-300ms (RDMA → GPU memory)
- **Total migration time:** < 1 second

Without RDMA (TCP fallback): 2-5 seconds for same checkpoint.

## Next Steps

After validating cross-server migration:

1. **Test with larger models:** Increase model size to test RDMA performance
2. **Test with FSDP:** Use multi-rank checkpoint groups
3. **Test with real workloads:** Integrate with actual training scripts
4. **Production deployment:** Add monitoring, error recovery, health checks

## Files Reference

- `tests/run_destination.sh` - Start destination server
- `tests/run_source.sh` - Start source training worker
- `tests/trigger_migration.sh` - Trigger migration via SIGUSR1
- `examples/elastic_migration_mvp.py` - Main example script
