# Quick Start: Cross-Server Elastic Migration

## 3-Step Test

### 1. Server C (Destination) - Terminal 1
```bash
cd /path/to/rdma_writer
./tests/run_destination.sh 13337
```
**Wait for:** "Waiting for checkpoint from source..."

### 2. Server A (Source) - Terminal 2
```bash
cd /path/to/rdma_writer
./tests/run_source.sh
```
**Note the PID shown** (e.g., "Process PID: 12345")

### 3. Trigger Migration - Terminal 3 (anywhere)
```bash
cd /path/to/rdma_writer
./tests/trigger_migration.sh 12345 192.0.2.3 13337  # Replace PID and IP
```

## Expected Timeline

```
Time    Server C (Destination)              Server A (Source)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
0:00    Starting server...
        Waiting for checkpoint...

0:05                                        Starting training...
                                            Step 10: loss=0.123
                                            Step 20: loss=0.098

0:15    (still waiting)                     Step 30: loss=0.087
                                            <- SIGUSR1 SENT

0:16                                        Migration triggered!
                                            Saving checkpoint...
        Checkpoint received!                Checkpoint sent ✓
        Loading checkpoint...               Process exits

0:17    Resuming at step=35
        Step 36: loss=0.082
        Step 37: loss=0.079
        ...
        Step 55: loss=0.045
        Complete!
```

## One-Liners

### Auto-find PID and trigger:
```bash
# On Server A
./tests/trigger_migration.sh $(pgrep -f "elastic_migration_mvp.py") 192.0.2.3 13337
```

### Run destination in background:
```bash
./tests/run_destination.sh 13337 > /tmp/dest.log 2>&1 &
```

### Run source in background:
```bash
./tests/run_source.sh > /tmp/source.log 2>&1 &
echo "Source PID: $!"
```

## Verify Success

### On Source (Server A):
```bash
# Should see:
grep "MIGRATION COMPLETE" /tmp/source.log
grep "Checkpoint sent successfully" /tmp/source.log
```

### On Destination (Server C):
```bash
# Should see:
grep "Received checkpoint" /tmp/dest.log
grep "DESTINATION COMPLETE" /tmp/dest.log
```

## Clean Up

```bash
# Kill any running processes
pkill -f elastic_migration_mvp.py

# Remove config files
rm -f /tmp/migration_config_*.json

# Check logs
tail -100 /tmp/source.log
tail -100 /tmp/dest.log
```

## Troubleshooting One-Liners

```bash
# Check if destination is listening
netstat -tuln | grep 13337

# Test RDMA connectivity
ucx_perftest <SERVER_C_IP>

# Find source PID
pgrep -f "elastic_migration_mvp.py"

# Check if process is running
ps aux | grep elastic_migration

# Check config file
cat /tmp/migration_config_$(pgrep -f "elastic_migration_mvp.py").json
```

## Full Documentation

See `tests/CROSS_SERVER_TESTING.md` for detailed instructions, troubleshooting, and multi-rank testing.
