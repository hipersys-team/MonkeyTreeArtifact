# Multi-Worker Live Migration: Design Document

## Overview

This document outlines the challenges and design considerations for scaling live migration beyond 2 workers to N workers in a distributed training job.

## Current State (2-Worker Implementation)

The current `SimpleMigrationCoordinator` supports:
- 2 workers training together (A + B)
- 1 worker migrates (A), 1 worker stays (B)
- 1 new worker joins (C)
- Result: B + C continue training

### Current Flow

```
1. A + B training (DDP, world_size=2)
2. Migration signal received
3. A sends checkpoint to C via RDMA (1.61 GB @ 11 Gbps)
4. B saves checkpoint to memory
5. dist.barrier() then dist.destroy_process_group()
6. ExternalBarrier (A + B, world_size=2)
7. A exits
8. ExternalBarrier (B + C, world_size=2)
9. B + C init new process group
10. B + C restore state and continue training
```

### Hardcoded Assumptions

| Component | Current Value | Location |
|-----------|---------------|----------|
| World size | 2 | Multiple places |
| Migrating rank | 0 | `is_migrating = (rank == 0)` |
| Staying rank | 1 | Implicit |
| New rank for B | 0 | Hardcoded in barrier/init |
| New rank for C | 1 | Hardcoded in join_mode |
| Barrier world_size | 2 | ExternalBarrier calls |
| NCCL master | B's IP | `--new-nccl-init-method` |

---

## Scaling to N Workers

### Example: 4-Worker Job

```
Before Migration:
┌───────┐  ┌───────┐  ┌───────┐  ┌───────┐
│   A   │  │   B   │  │   C   │  │   D   │
│ rank 0│  │ rank 1│  │ rank 2│  │ rank 3│
└───────┘  └───────┘  └───────┘  └───────┘
    │
    ▼ migrates to E
┌───────┐
│   E   │ (waiting)
└───────┘

After Migration:
┌───────┐  ┌───────┐  ┌───────┐  ┌───────┐
│   B   │  │   C   │  │   D   │  │   E   │
│ rank ?│  │ rank ?│  │ rank ?│  │ rank ?│
└───────┘  └───────┘  └───────┘  └───────┘
```

---

## Key Challenges

### 1. Barrier Coordination

**Problem:** Current ExternalBarrier uses `world_size=2`.

**For N workers:**
- Pre-checkpoint barrier: N workers (all original)
- Post-checkpoint barrier: N workers (N-1 staying + 1 new)

**Questions:**
- [ ] How do staying workers discover the new worker's address?
- [ ] How does the new worker discover all staying workers?
- [ ] Who creates the master TCPStore?

**Options:**
1. Designate a fixed "coordinator rank" (e.g., lowest staying rank)
2. Use external service (etcd, Redis) for discovery
3. Pass all addresses via migration signal

### 2. Rank Reassignment

**Problem:** After migration, what ranks do workers get?

**Options:**

| Strategy | Example (A migrates) | Pros | Cons |
|----------|---------------------|------|------|
| **Compact** | B→0, C→1, D→2, E→3 | Clean numbering | Everyone's rank changes |
| **Replace** | E→0, B→1, C→2, D→3 | Minimal changes | New worker gets old rank |
| **Append** | B→0, C→1, D→2, E→3 | Simple | Still need renumbering |

**Considerations:**
- [ ] DistributedSampler uses rank for data partitioning
- [ ] Some code may assume rank 0 is "special" (e.g., logging, saving)
- [ ] Checkpoint may contain rank-specific state

### 3. NCCL Process Group Reformation

**Problem:** All N workers must call `dist.init_process_group()` with consistent parameters.

**Requirements:**
- Same `world_size` (N)
- Unique `rank` per worker (0 to N-1)
- Same `init_method` (tcp://master:port)
- Called simultaneously (or with timeout tolerance)

**Questions:**
- [ ] Who is the NCCL master after migration?
- [ ] How do workers agree on the init_method?
- [ ] What if a worker is slow to join?

### 4. Checkpoint Distribution

**Problem:** Currently only 1 checkpoint transfer (A → C).

**Scenarios:**
- [ ] Single migration: 1 transfer (current)
- [ ] Multiple simultaneous migrations: M transfers
- [ ] New worker needs state from any source (not just migrating worker)

**Questions:**
- [ ] Can staying workers serve checkpoint to new workers?
- [ ] Should we use multicast/broadcast for efficiency?
- [ ] What if RDMA transfer fails mid-way?

### 5. Multiple Simultaneous Migrations

**Problem:** What if 2+ workers migrate at once?

**Example:** A and B both migrate to E and F

```
Before: A, B, C, D (ranks 0-3)
After:  C, D, E, F (ranks 0-3)
```

**Challenges:**
- Multiple RDMA transfers in parallel
- More complex barrier coordination
- More rank reassignment complexity

### 6. Failure Handling

**Problem:** What if something goes wrong during migration?

**Failure modes:**
- [ ] RDMA transfer fails
- [ ] Worker crashes during checkpoint
- [ ] New worker never joins (timeout)
- [ ] Network partition during barrier
- [ ] Partial migration (some workers proceed, others don't)

**Questions:**
- [ ] Can we rollback a failed migration?
- [ ] How long to wait before declaring failure?
- [ ] Should staying workers continue without new worker?

### 7. State Consistency

**Problem:** Ensuring all workers have consistent state after migration.

**State to synchronize:**
- [ ] Model parameters (must be identical)
- [ ] Optimizer state (exp_avg, exp_avg_sq for Adam)
- [ ] RNG state (for reproducibility)
- [ ] Dataloader position (epoch, batch_idx)
- [ ] Any custom training state

**Questions:**
- [ ] Should all workers load from checkpoint, or just new worker?
- [ ] How to verify state consistency after migration?
- [ ] What about in-flight gradients during migration?

---

## Implementation Phases

### Phase 1: Hardcoded 4-Worker Demo

**Goal:** Prove the concept works with hardcoded values.

**Setup:**
- 4 workers: A (rank 0), B (rank 1), C (rank 2), D (rank 3)
- A migrates to E
- Hardcode: B becomes rank 0, C→1, D→2, E→3
- Hardcode: B is NCCL master after migration

**Deliverables:**
- [ ] Modified training script for 4 workers
- [ ] Modified migration coordinator for N workers
- [ ] Test scripts for 4-worker setup
- [ ] Successful migration demonstration

### Phase 2: Configurable Migration

**Goal:** Make migration parameters configurable.

**Features:**
- [ ] Configurable world_size
- [ ] Configurable migrating rank(s)
- [ ] Configurable rank reassignment strategy
- [ ] Configurable NCCL master selection

### Phase 3: Dynamic Discovery

**Goal:** Workers discover each other dynamically.

**Options:**
- etcd-based discovery
- Redis-based discovery
- Kubernetes-native discovery
- Custom gossip protocol

### Phase 4: Production Hardening

**Goal:** Handle failures gracefully.

**Features:**
- [ ] Timeout handling
- [ ] Rollback on failure
- [ ] Health checks
- [ ] Monitoring and alerting

---

## Open Questions

1. **Deployment environment:** Kubernetes? Bare metal? Cloud VMs?
2. **Migration frequency:** Rare (failures) or frequent (spot preemption)?
3. **Existing infrastructure:** etcd/Redis/ZooKeeper available?
4. **Consistency requirements:** Exactly-once? At-least-once?
5. **Performance requirements:** Migration downtime budget?

---

## References

- [PyTorch Distributed Checkpoint](https://pytorch.org/docs/stable/distributed.checkpoint.html)
- [PyTorch Elastic](https://pytorch.org/docs/stable/distributed.elastic.html)
- [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)
- Current implementation: `src/rdma_checkpoint/live_migration.py`

---

## Appendix: Current Test Setup

**Machines:**
- 192.0.2.13 (Machine A)
- 192.0.2.15 (Machine B)
- 192.0.2.14 (Machine C)

**Ports:**
- 29500: NCCL rendezvous (initial)
- 29501: TCPStore for migration barriers
- 29502: NCCL rendezvous (post-migration)
- 13337: RDMA checkpoint server
- 13338: TCP control channel
