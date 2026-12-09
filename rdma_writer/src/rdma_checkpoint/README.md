# RDMA Checkpoint Library - Developer Guide

This document provides technical details about the implementation and architecture of the RDMA checkpoint system.

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Dual-Channel Design](#dual-channel-design)
- [Module Reference](#module-reference)
- [Class Relationships](#class-relationships)
- [Usage Patterns](#usage-patterns)
- [Protocol Details](#protocol-details)

## Architecture Overview

The RDMA checkpoint system enables fast, zero-copy model checkpoint transfer for distributed training. It integrates with PyTorch's Distributed Checkpoint (DCP) framework and supports FSDP (Fully Sharded Data Parallel) scenarios.

## Dual-Channel Design

The system uses a **TCP side channel for control messages** and **RDMA Write for bulk data**:

| Channel | Port | Purpose | Why |
|---------|------|---------|-----|
| **TCP** | RDMA_PORT + 1 | Control messages | `asyncio.sock_recv()` uses epoll/select, not thread pool |
| **RDMA Write** | RDMA_PORT | Bulk tensor data | One-sided write, no server-side CQ polling needed |

This separation solves the asyncio thread pool exhaustion problem that occurred when using RDMA CQ polling for control messages.

### Connection Sequence

```
Client                              Server
   │                                   │
   │─── TCP connect (port+1) ─────────>│  (1) TCP first
   │<── TCP accept ────────────────────│
   │                                   │
   │─── RDMA CM connect (port) ───────>│  (2) Then RDMA
   │<── RDMA CM accept ────────────────│
   │                                   │
   │=== TCP: BEGIN_CHECKPOINT ========>│  (3) Control over TCP
   │<== TCP: MR_INFO ==================│
   │                                   │
   │=== RDMA Write: bulk data ========>│  (4) Data over RDMA Write
   │                                   │
   │=== TCP: BATCH_COMPLETE =========>│  (5) Coordination over TCP
   │<== TCP: BATCH_ACK ================│
   │                                   │
   │=== TCP: END_CHECKPOINT =========>│  (6) Completion over TCP
   │<== TCP: ACK =====================│
```

```
┌──────────────────────────────────────────────────────────────────────┐
│                        RDMA Checkpoint System                         │
├──────────────────────────────────────────────────────────────────────┤
│                                                                       │
│  ┌─────────────┐     TCP Control (port+1)       ┌─────────────┐     │
│  │   Source    │◄──────────────────────────────►│   Server    │     │
│  │   Worker    │     RDMA Write (port)          │   (Dest)    │     │
│  │             │───────────────────────────────►│             │     │
│  │ - Model     │   (one-sided bulk transfer)    │ - Storage   │     │
│  │ - Optimizer │                                │ - LRU Cache │     │
│  └─────────────┘                                └─────────────┘     │
│        │                                                │            │
│        │                                                │            │
│   ┌────▼──────┐                                  ┌──────▼────┐      │
│   │  DCP API  │                                  │  Reader   │      │
│   │  Writer   │                                  │  API      │      │
│   └───────────┘                                  └───────────┘      │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
```

### Key Components

1. **Transport Layer**:
   - `pyverbs_transport.py`: RDMA transport using pyverbs (rdma-core)
     - `PyverbsConnection`: Connection with TCP + RDMA channels
     - `PyverbsServer`: Dual-listening server (RDMA CM + TCP)
     - `PyverbsClient`: Client that connects both TCP and RDMA

2. **Storage Layer**:
   - `writer.py`: RDMACheckpointWriter (DCP StorageWriter)
   - `reader.py`: RDMACheckpointReader (DCP StorageReader)
   - `local_reader.py`: LocalCheckpointReader (zero-copy local reads)
   - `group_reader.py`: GroupCheckpointReader (multi-rank checkpoints)

3. **Server Layer**:
   - `server.py`: CheckpointServer (in-memory storage with LRU eviction)

4. **Protocol Layer**:
   - `protocol.py`: Wire protocol, message types, data structures

5. **Migration Support**:
   - `signal_handler.py`: SIGUSR1-based migration triggering
   - `elastic_coordinator.py`: Elastic training integration
   - `live_migration.py`: FSDP live migration (without full restart)

6. **Utilities**:
   - `utils.py`: RDMA device configuration helpers

## Module Reference

### Core Storage Modules

#### `writer.py` - RDMACheckpointWriter

**Class**: `RDMACheckpointWriter(StorageWriter)`

Implements PyTorch DCP's `StorageWriter` interface to send checkpoints over RDMA.

**Key Methods**:
- `set_up_storage_writer(is_coordinator)`: Initialize TCP + RDMA connection
- `write_data(plan, planner)`: Send tensors via RDMA Write (batched)
- `finish(metadata, results)`: Finalize checkpoint and close connection

**Features**:
- GPUDirect RDMA when nvidia-peermem is loaded
- RDMA Write for bulk data (one-sided, no server CPU)
- TCP for control messages (truly async with epoll)

**Usage**:
```python
writer = RDMACheckpointWriter(
    remote_host="192.0.2.2",
    remote_port=13337,
    checkpoint_id="my_checkpoint"
)
dcp.save(state_dict, storage_writer=writer)
```

---

#### `reader.py` - RDMACheckpointReader

**Class**: `RDMACheckpointReader(StorageReader)`

Implements PyTorch DCP's `StorageReader` interface to load checkpoints from a remote server over RDMA.

**Key Methods**:
- `set_up_storage_reader(metadata, is_coordinator)`: Connect to server
- `read_data(plan, planner)`: Receive tensors via RDMA

**Features**:
- Connects to checkpoint server to pull checkpoint data
- Supports resharding during load

**Usage**:
```python
reader = RDMACheckpointReader(
    remote_host="192.0.2.2",
    remote_port=13337,
    checkpoint_id="my_checkpoint"
)
dcp.load(state_dict, storage_reader=reader)
```

---

#### `local_reader.py` - LocalCheckpointReader

**Class**: `LocalCheckpointReader(StorageReader)`

Optimized reader for loading checkpoints from a local CheckpointServer instance (same process).

**Key Methods**:
- `read_data(plan, planner)`: Zero-copy tensor access from local storage

**Features**:
- Zero-copy: Returns views into existing tensor storage
- No network overhead
- Used for fast recovery after receiving checkpoint

**Usage**:
```python
# After receiving checkpoint on local server
reader = LocalCheckpointReader(
    server,
    checkpoint_id="received_checkpoint"
)
dcp.load(state_dict, storage_reader=reader)
```

---

#### `group_reader.py` - GroupCheckpointReader

**Class**: `GroupCheckpointReader(StorageReader)`

Specialized reader for multi-rank checkpoints where each rank loads its specific shard.

**Key Methods**:
- `read_data(plan, planner)`: Load rank-specific shard from group

**Features**:
- Group-based checkpoint management
- Rank-aware shard selection
- Used for FSDP multi-worker scenarios

**Usage**:
```python
reader = GroupCheckpointReader(
    server,
    group_id="training_group_123",
    rank=0,
    world_size=4
)
dcp.load(state_dict, storage_reader=reader)
```

---

### Server Module

#### `server.py` - CheckpointServer

**Class**: `CheckpointServer`

In-memory checkpoint storage server with LRU eviction. Uses dual-channel architecture:
- TCP listener on port+1 for control messages
- RDMA CM listener on port for RDMA Write data

**Key Methods**:
- `start()`: Start both TCP and RDMA listeners
- `stop()`: Shutdown server
- `get_checkpoint(checkpoint_id)`: Retrieve stored checkpoint
- `get_checkpoint_group(group_id)`: Retrieve multi-rank checkpoint group

**Features**:
- LRU cache (default: 2 checkpoints in memory)
- Automatic eviction of old checkpoints
- Supports both single and grouped checkpoints
- Async/await API with truly async TCP control messages
- Pre-allocated 16GB write buffer (configurable via `write_buffer_size`)

**Usage**:
```python
server = CheckpointServer(host="0.0.0.0", port=13337, max_checkpoints=2)
await server.start()  # Listens on port 13337 (RDMA) and 13338 (TCP)
```

**CLI Usage**:
```bash
python -m rdma_checkpoint.server --port 13337 --write-buffer-size $((16*1024*1024*1024)) -v
```

---

### Protocol Module

#### `protocol.py` - Wire Protocol Definitions

**Enums**:
- `MessageType`: BEGIN_CHECKPOINT, TENSOR, METADATA, END_CHECKPOINT, etc.

**Dataclasses**:
- `TensorHeader`: name, shape, dtype, stride, offset
- `BytesHeader`: key, length
- `CheckpointMetadata`: checkpoint_id, timestamp, tensor_count, total_bytes
- `ShardInfo`: rank, shard_index, total_shards, group_id
- `RDMAStorageInfo`: remote_address, rkey, size

**Functions**:
- `pack_message(msg_type, payload)`: Serialize message
- `unpack_header(data)`: Deserialize message header

**Wire Format**:
```
[4 bytes: msg_type][4 bytes: length][length bytes: payload]
```

---

### Migration Support Modules

#### `signal_handler.py` - MigrationSignalHandler

**Classes**:
- `MigrationConfig`: Dataclass with destination_host, destination_port, group_id, etc.
- `MigrationSignalHandler`: SIGUSR1 signal handler for migration triggers

**Key Methods**:
- `install()`: Register SIGUSR1 handler
- `check_pending()`: Check if migration was triggered

**Usage**:
```python
handler = MigrationSignalHandler(rank=0)
handler.install()

# Later in training loop:
if config := handler.check_pending():
    # Trigger migration to config.destination_host:config.destination_port
    ...
```

**Signal Config Format** (`/tmp/migration_config_{PID}.json`):
```json
{
  "destination_host": "192.0.2.3",
  "destination_port": 13337,
  "group_id": "optional_group_id"
}
```

---

#### `elastic_coordinator.py` - ElasticMigrationCoordinator

**Classes**:
- `ElasticMigrationCoordinator`: Coordinates migration execution
- `MigrationReceiver`: Waits for checkpoint arrivals on server

**Key Methods**:
- `install_signal_handler()`: Set up SIGUSR1 handler
- `check_migration_triggered()`: Check if migration signal received
- `execute_migration(state_dict)`: Send checkpoint and exit (for elastic restart)

**Usage**:
```python
coordinator = ElasticMigrationCoordinator(rank=0, world_size=2)
coordinator.install_signal_handler()

# In training loop:
if migration := coordinator.check_migration_triggered():
    state_dict = {"model": model.state_dict(), ...}
    coordinator.execute_migration(state_dict)
    sys.exit(0)  # Elastic agent will restart
```

---

#### `live_migration.py` - FSDP Live Migration

**Classes**:
- `FSDPStateManager`: Unwrap/rewrap FSDP models during process group transitions
- `ExternalBarrier`: TCPStore-based coordination (when torch.distributed is unavailable)
- `LiveMigrationCoordinator`: Orchestrates A→C migration while B stays running

**Key Methods** (`FSDPStateManager`):
- `unwrap_fsdp(fsdp_model)`: Extract parameters from FSDP wrapper
- `rewrap_fsdp(params, model_factory, device)`: Create new FSDP wrapper

**Key Methods** (`ExternalBarrier`):
- `signal_ready(key)`: Signal this worker is ready
- `wait_for_all(key, timeout)`: Wait for all workers to signal
- `barrier(key, timeout)`: Full barrier (signal + wait)

**Key Methods** (`LiveMigrationCoordinator`):
- `save_and_migrate(...)`: Migrating worker (A) sends checkpoint and exits
- `wait_and_reform(...)`: Non-migrating worker (B) waits for new worker
- `join_and_load(...)`: New worker (C) loads checkpoint and joins

**Usage**:
```python
# Worker A (migrating):
coordinator = LiveMigrationCoordinator(rank=0, world_size=2)
coordinator.save_and_migrate(
    fsdp_model, optimizer,
    dest_host="192.0.2.3", dest_port=13337,
    training_state={"step": 100}
)
sys.exit(0)

# Worker B (staying):
coordinator = LiveMigrationCoordinator(rank=1, world_size=2)
new_model, new_opt = coordinator.wait_and_reform(
    fsdp_model, optimizer,
    lambda: SimpleModel(),  # Model factory
    new_world_size=2, new_rank=0
)

# Worker C (joining):
coordinator = LiveMigrationCoordinator(rank=1, world_size=2)
model, opt, training_state = coordinator.join_and_load(
    checkpoint_server, lambda: SimpleModel(),
    checkpoint_id="ckpt_123",
    device=torch.device("cuda:0"),
    new_world_size=2, new_rank=1
)
```

---

### Utilities Module

#### `utils.py` - RDMA Utilities

**Functions**:
- `get_device_ip_address(device_name)`: Get IP address for an RDMA device
- `is_gdr_available()`: Check if GPUDirect RDMA (nvidia-peermem) is available

**Usage**:
```python
from rdma_checkpoint.utils import get_device_ip_address, is_gdr_available

if is_gdr_available():
    print("GPUDirect RDMA available!")

ip = get_device_ip_address("mlx5_0")  # Get IP for RDMA device
```

---

## Class Relationships

```
┌────────────────────────────────────────────────────────────────┐
│                     PyTorch DCP Integration                     │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│     StorageWriter                      StorageReader            │
│          ▲                                  ▲                   │
│          │                                  │                   │
│          │                                  │                   │
│    RDMACheckpointWriter            RDMACheckpointReader         │
│                                            │                    │
│                                    ┌───────┴─────────┐          │
│                                    │                 │          │
│                          LocalCheckpointReader  GroupCheckpointReader
│                                    │                 │          │
│                                    └────────┬────────┘          │
│                                             │                   │
│                                      CheckpointServer           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                      Migration Components                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  MigrationSignalHandler ──> ElasticMigrationCoordinator         │
│                                       │                          │
│                                       │ uses                     │
│                                       ▼                          │
│                              RDMACheckpointWriter                │
│                                                                  │
│  LiveMigrationCoordinator ──> FSDPStateManager                   │
│         │                    ExternalBarrier                     │
│         │                                                        │
│         └──────> RDMACheckpointWriter (for save_and_migrate)    │
│                  LocalCheckpointReader (for join_and_load)      │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Usage Patterns

### Pattern 1: Basic Checkpoint Save/Load

**Scenario**: Save checkpoint on server A, load on server B

```python
# Server A - Save
from torch.distributed import checkpoint as dcp
from rdma_checkpoint import RDMACheckpointWriter

state_dict = {"model": model.state_dict(), "optimizer": opt.state_dict()}

writer = RDMACheckpointWriter(
    remote_host="192.0.2.2",  # Server B
    remote_port=13337,
    checkpoint_id="my_ckpt"
)
dcp.save(state_dict, storage_writer=writer)

# Server B - Receive and load
from rdma_checkpoint import CheckpointServer, LocalCheckpointReader

server = CheckpointServer(host="0.0.0.0", port=13337)
await server.start()

# Wait for checkpoint...
reader = LocalCheckpointReader(server, checkpoint_id="my_ckpt")
dcp.load(state_dict, storage_reader=reader)
```

### Pattern 2: Cross-Server Migration with Signal Trigger

**Scenario**: Worker on server A migrates to server C via SIGUSR1

```python
# Server A - Source worker
from rdma_checkpoint import ElasticMigrationCoordinator

coordinator = ElasticMigrationCoordinator(rank=0, world_size=1)
coordinator.install_signal_handler()

# Training loop
for batch in dataloader:
    # ... training ...

    # Check for migration signal
    if migration := coordinator.check_migration_triggered():
        state_dict = {"model": model.state_dict(), ...}
        coordinator.execute_migration(state_dict)
        sys.exit(0)  # Elastic agent will restart

# Server C - Destination
from rdma_checkpoint import CheckpointServer, MigrationReceiver

server = CheckpointServer(host="0.0.0.0", port=13337)
await server.start()

receiver = MigrationReceiver(server)
checkpoint_id = await receiver.wait_for_migration()

# Load and resume training
reader = LocalCheckpointReader(server, checkpoint_id=checkpoint_id)
dcp.load(state_dict, storage_reader=reader)
```

### Pattern 3: FSDP Live Migration (A→C, B Stays Running)

**Scenario**: Server A migrates to C while server B continues training

```python
# Servers A + B - Training with FSDP
from rdma_checkpoint import LiveMigrationCoordinator
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

fsdp_model = FSDP(model)
coordinator = LiveMigrationCoordinator(rank=rank, world_size=2)

# When migration triggered on A (rank 0):
if rank == 0:
    coordinator.save_and_migrate(
        fsdp_model, optimizer,
        dest_host="192.0.2.3", dest_port=13337,
        training_state={"step": 100}
    )
    sys.exit(0)

# Server B (rank 1) - Wait for C to join
else:
    new_model, new_opt = coordinator.wait_and_reform(
        fsdp_model, optimizer,
        lambda: SimpleModel(),
        new_world_size=2, new_rank=0
    )
    # Continue training with C

# Server C - Join as new rank 1
coordinator = LiveMigrationCoordinator(rank=1, world_size=2)
model, opt, state = coordinator.join_and_load(
    checkpoint_server, lambda: SimpleModel(),
    checkpoint_id="ckpt_123",
    device=torch.device("cuda:0"),
    new_world_size=2, new_rank=1
)
# Start training with B
```

### Pattern 4: Multi-Rank FSDP Checkpoint Group

**Scenario**: All ranks save checkpoints to a group, then reload

```python
# All ranks save to group
from rdma_checkpoint import RDMACheckpointWriter

group_id = "training_group_123"
checkpoint_id = f"{group_id}_rank{rank}"

writer = RDMACheckpointWriter(
    remote_host="192.0.2.2",
    remote_port=13337,
    checkpoint_id=checkpoint_id,
    group_id=group_id,
    rank=rank,
    world_size=world_size
)

with FSDP.state_dict_type(fsdp_model, StateDictType.SHARDED_STATE_DICT):
    state_dict = {"model": fsdp_model.state_dict(), ...}
    dcp.save(state_dict, storage_writer=writer)

# Load from group
from rdma_checkpoint import GroupCheckpointReader

reader = GroupCheckpointReader(
    server, group_id=group_id,
    rank=rank, world_size=world_size
)
dcp.load(state_dict, storage_reader=reader)
```

## Protocol Details

### Message Flow: Checkpoint Save (Batched Streaming)

The protocol uses TCP for control messages and RDMA Write for bulk data:

```
Writer                           Server
  │                                │
  │─── TCP: BEGIN_CHECKPOINT ─────>│  (control)
  │    (CheckpointMetadata)        │
  │<── TCP: MR_INFO ───────────────│  (server's RDMA buffer info)
  │                                │
  │=== RDMA Write: tensor data ===>│  (bulk data, one-sided)
  │=== RDMA Write: tensor data ===>│  (no server involvement)
  │=== RDMA Write: tensor data ===>│
  │                                │
  │─── TCP: BATCH_COMPLETE ───────>│  (control - batch manifest)
  │<── TCP: BATCH_ACK ─────────────│
  │                                │
  │=== RDMA Write: more data =====>│  (next batch if needed)
  │─── TCP: BATCH_COMPLETE ───────>│
  │<── TCP: BATCH_ACK ─────────────│
  │                                │
  │─── TCP: METADATA ─────────────>│  (DCP metadata)
  │<── TCP: ACK ───────────────────│
  │                                │
  │─── TCP: END_CHECKPOINT ───────>│  (finalize)
  │<── TCP: ACK ───────────────────│
  │                                │
  └──> [Connection closed]         │
```

**Key points:**
- TCP control messages use `asyncio.sock_recv/sock_sendall` (epoll-based, truly async)
- RDMA Write is one-sided: client writes directly to server memory, no server CQ polling
- Batching allows pipelining: RDMA Writes overlap with TCP coordination

### Message Flow: Checkpoint Load

```
Reader                           Server
  │                                │
  ├──> REQUEST_CHECKPOINT          │
  │    (checkpoint_id)             │
  │                                ├──> CheckpointMetadata
  │                                │
  ├──> REQUEST_TENSOR              │
  │    (tensor_name)               │
  │                                ├──> TENSOR
  │                                │    (TensorHeader + data)
  │                                │
  ├──> REQUEST_TENSOR              │
  │    (tensor_name)               │
  │                                ├──> TENSOR
  │                                │    (TensorHeader + data)
  │                                │
  ├──> REQUEST_METADATA            │
  │                                ├──> METADATA
  │                                │    (DCP Metadata)
  │                                │
  └──> [Connection closed]         │
```

## Testing

See `tests/README.md` for comprehensive testing documentation.

**Run all tests**:
```bash
./tests/run_all_tests.sh
```

**Key test files**:
- `test_phase1_simple.py` - Signal-based migration
- `test_phase2_groups.py` - Multi-rank checkpoint groups
- `test_live_migration.py` - FSDP live migration utilities (FSDPStateManager, ExternalBarrier)
- `test_fsdp_dcp.py` - DCP format compatibility
- `test_protocol.py` - Protocol message validation
- `test_fsdp_elastic.sh` - Full FSDP elastic migration (requires GPUs)
- `migration/run_full_test.sh` - 3-server live migration test (A→C while B stays)

## Performance Considerations

1. **GPUDirect RDMA**: Requires nvidia-peermem kernel module for zero-copy GPU→NIC transfer
2. **TCP Control Channel**: Uses epoll/select (not thread pool) for truly async control messages
3. **RDMA Write**: One-sided operation - server CPU not involved during bulk data transfer
4. **Batching**: Multiple RDMA Writes can be pipelined before TCP BATCH_COMPLETE
5. **LRU Cache**: Default 2 checkpoints in memory; adjust based on available RAM
6. **Pre-allocated Buffer**: 16GB write buffer pre-allocated at startup with MAP_POPULATE for fast page faulting

## Future Work

- [ ] Compression support (zstd, lz4)
- [ ] Incremental checkpointing (delta checkpoints)
- [ ] Multi-destination broadcasts
- [ ] Checkpoint verification (checksums)
- [ ] Persistent storage backend integration

## License

See main README.md for license information.
