# 2-Worker DDP Migration Test (Distributed)

This test demonstrates live worker migration with a 2-worker DDP training job across 3 machines.

## Network Setup

| Machine | IP | Role |
|---------|-----|------|
| A | 192.0.2.13 | Worker A (rank 0) - will migrate away |
| B | 192.0.2.15 | Worker B (rank 1) - stays, becomes rank 0 |
| C | 192.0.2.14 | Worker C - receives checkpoint, joins as rank 1 |

## Migration Flow

```
Before:  [A (rank 0)] <--DDP--> [B (rank 1)]
         Training together

Trigger: SIGUSR1 to A

During:  A sends checkpoint to C via RDMA
         B saves checkpoint to memory
         Both destroy process group
         A exits

After:   [B (rank 0)] <--DDP--> [C (rank 1)]
         Training continues
```

## Running the Test

### Step 1: Start Worker B (on 192.0.2.15)

```bash
# SSH to 192.0.2.15
cd /path/to/rdma_writer
./tests/distributed/run_worker_b.sh
```

Worker B will wait for Worker A to connect.

### Step 2: Start Worker A (on 192.0.2.13)

```bash
# SSH to 192.0.2.13
cd /path/to/rdma_writer
./tests/distributed/run_worker_a.sh
```

Training will begin once both workers connect.

### Step 3: Start Worker C (on 192.0.2.14)

```bash
# SSH to 192.0.2.14
cd /path/to/rdma_writer
./tests/distributed/run_worker_c.sh
```

Worker C starts a checkpoint server and waits for A's checkpoint.

### Step 4: Trigger Migration (on 192.0.2.13)

```bash
# From Worker A's machine
./tests/distributed/trigger_migration.sh
```

Or specify the PID explicitly:
```bash
./tests/distributed/trigger_migration.sh <worker_a_pid>
```

## What to Expect

1. **Before migration:**
   - A and B print training progress (loss values)
   - C waits idle

2. **During migration:**
   - A: "Migration triggered!", sends checkpoint, exits
   - B: "Migration triggered!", saves to memory, waits for C
   - C: "Received checkpoint", loads it, signals ready

3. **After migration:**
   - B: "Process group reformed, resuming training"
   - C: "Continuing training with reformed process group"
   - Both print training progress from where A left off

## Troubleshooting

### NCCL timeout
- Check firewall allows ports 29500, 29501, 29502, 13337
- Verify RDMA connectivity: `ibv_devices` on all machines

### "Connection refused" on checkpoint
- Make sure Worker C is started BEFORE triggering migration
- Check checkpoint port 13337 is not blocked

### Process group init hangs
- Verify NEW_MASTER_ADDR is correct (192.0.2.15)
- Check that both B and C use the same `--new-nccl-init-method`

## Configuration

Edit the IP addresses in the scripts if your network differs:

```bash
# In all three scripts:
WORKER_A_IP="192.0.2.13"
WORKER_B_IP="192.0.2.15"
WORKER_C_IP="192.0.2.14"
```

Model size can be adjusted via environment variables:
```bash
HIDDEN_SIZE=4096 ./tests/distributed/run_worker_a.sh
```
