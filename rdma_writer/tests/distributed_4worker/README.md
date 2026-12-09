# 4-Worker Distributed Migration Test

This directory contains scripts to test live migration with a 4-worker DDP job.

## Network Setup

| Machine | IP | Role | After Migration |
|---------|-----|------|-----------------|
| A | 192.0.2.13 | Worker rank 0 (migrates) | exits |
| B | 192.0.2.15 | Worker rank 1 (stays) | rank 0 (new master) |
| C | 192.0.2.16 | Worker rank 2 (stays) | rank 1 |
| D | 192.0.2.17 | Worker rank 3 (stays) | rank 2 |
| E | 192.0.2.14 | Replacement (waits) | rank 3 |

## Port Assignments

| Port | Purpose |
|------|---------|
| 29500 | NCCL rendezvous (initial training) |
| 29501 | TCPStore for migration barriers |
| 29502 | NCCL rendezvous (post-migration) |
| 13337 | RDMA checkpoint server |
| 13338 | TCP control channel |

## Running the Test

### Step 1: Start Worker E (replacement) on 192.0.2.14
```bash
./tests/distributed_4worker/run_worker_e.sh
```
E will start checkpoint server and wait for migration.

### Step 2: Start Workers A, B, C, D (in any order)

On 192.0.2.13 (rank 0, will migrate):
```bash
./tests/distributed_4worker/run_worker_a.sh
```

On 192.0.2.15 (rank 1):
```bash
./tests/distributed_4worker/run_worker_b.sh
```

On 192.0.2.16 (rank 2):
```bash
./tests/distributed_4worker/run_worker_c.sh
```

On 192.0.2.17 (rank 3):
```bash
./tests/distributed_4worker/run_worker_d.sh
```

### Step 3: Trigger migration

From any machine:
```bash
./tests/distributed_4worker/trigger_migration.sh
```

## Expected Behavior

1. A, B, C, D train together (world_size=4)
2. Migration triggered on A
3. A sends checkpoint to E via RDMA
4. B, C, D save checkpoints to memory
5. All sync via barrier, then destroy process group
6. A exits
7. B, C, D, E sync via barrier
8. B, C, D, E init new process group (world_size=4)
9. All restore from checkpoint
10. B, C, D, E continue training

## Files

- `run_worker_a.sh` - Rank 0 on 192.0.2.13 (migrates)
- `run_worker_b.sh` - Rank 1 on 192.0.2.15 (stays, becomes new master)
- `run_worker_c.sh` - Rank 2 on 192.0.2.16 (stays)
- `run_worker_d.sh` - Rank 3 on 192.0.2.17 (stays)
- `run_worker_e.sh` - Replacement on 192.0.2.14 (joins)
- `trigger_migration.sh` - Sends SIGUSR1 to trigger migration
