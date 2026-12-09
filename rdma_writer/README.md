# RDMA Checkpoint for PyTorch DCP

Fast GPU checkpoint migration using RDMA (pyverbs/rdma-core) and PyTorch Distributed Checkpoint (DCP).

**Key Features:**
- **Fast Migration**: ~270ms total (250ms RDMA transfer + 20ms local load) for 300MB checkpoints
- **GPU Direct RDMA**: Zero-copy transfers directly from GPU memory (requires `nvidia-peermem`)
- **Cross-Tensor Pipelining**: Concurrent RDMA writes across multiple tensors for maximum throughput
- **In-Memory**: Checkpoints stay in destination CPU DRAM (no disk I/O)
- **PyTorch DCP Compatible**: Drop-in StorageWriter/StorageReader implementations
- **Dual-Channel Architecture**: TCP for control messages, RDMA Write for bulk data

## Use Cases

### 1. **GPU Worker Migration** (Primary Use Case)
Move a training worker from one GPU to another without disk I/O:
- Source sends checkpoint via RDMA to destination
- Destination loads from local memory and continues training
- Perfect for dynamic worker replacement, failover, or rebalancing

### 2. **Fast Remote Checkpointing**
Traditional remote save/load over RDMA network

### 3. **Future: Torch Elastic Integration**
Eliminate full-cluster disk checkpoints in elastic training environments

## Architecture

### Dual-Channel Design

The system uses **TCP for control messages** and **RDMA Write for bulk data**:

| Channel | Port | Purpose | Operations |
|---------|------|---------|------------|
| **TCP** | RDMA_PORT + 1 | Control plane | BEGIN_CHECKPOINT, MR_INFO, BATCH_COMPLETE, ACK, END_CHECKPOINT |
| **RDMA** | RDMA_PORT | Data plane | Bulk tensor data via RDMA Write (one-sided, no server CPU involvement) |

This separation ensures truly async control message handling (TCP uses epoll/select) while maintaining high-throughput bulk data transfer via RDMA Write.

### Transfer Paths

The writer automatically selects the optimal transfer path for each tensor:

| Path | When Used | Performance | Description |
|------|-----------|-------------|-------------|
| **GPU Direct** | CUDA tensors + `nvidia-peermem` loaded | Fastest | Zero-copy: RDMA reads directly from GPU memory |
| **Staging MR** | CPU tensors or GPU Direct unavailable | Fast | Copy to pre-registered pinned memory, then RDMA |
| **CPU Copy** | Fallback when staging unavailable | Baseline | `tobytes()` + MR registration per chunk |

**GPU Direct RDMA** enables the NIC to read directly from GPU memory without CPU involvement:
```
GPU Memory → NIC DMA → Network → Destination CPU DRAM
```

### Pipelining Architecture

The writer uses cross-tensor pipelining to maximize RDMA throughput:

```
Tensor 1: [Post WR]────[In Flight]────[Complete]
Tensor 2:      [Post WR]────[In Flight]────[Complete]
Tensor 3:           [Post WR]────[In Flight]────[Complete]
                    ↑
            Pipeline Depth (default: 32 concurrent writes)
```

**Key implementation details:**
- **Shared Completion Queue (CQ)**: GPU Direct and regular writes share the same send CQ
- **Completion Drainage**: Before switching transfer paths, all pending completions are drained to prevent race conditions
- **MR Lifecycle**: GPU Direct MRs are cleaned up asynchronously via `poll_and_cleanup_gpu_writes()`
- **Batch Boundaries**: `drain_all_completions()` ensures all writes complete before batch ACK

### Remote Checkpointing
```
┌─────────────────┐                      ┌─────────────────┐
│  Training Node  │                      │ Checkpoint Node │
│                 │                      │                 │
│  ┌───────────┐  │   TCP Control (13338) │  ┌───────────┐  │
│  │ GPU Tensor│  │◄─────────────────────►│  │ CPU DRAM  │  │
│  └───────────┘  │   RDMA Write (13337)  │  │ (in-mem)  │  │
│       │         │──────────────────────►│  └───────────┘  │
│       │         │   (one-sided write)   │                 │
│  DCP + Writer   │                      │    Server       │
└─────────────────┘                      └─────────────────┘
```

### Migration Flow (Same-Process Server + Local Load)
```
┌──────────────────────────────────────────────────────────┐
│ Destination Node (Single Process)                        │
│                                                          │
│  ┌──────────────┐         ┌─────────────────────────┐  │
│  │ Checkpoint   │         │ Training Code           │  │
│  │ Server       │◄────────│ LocalCheckpointReader   │  │
│  │ (background) │ direct  │ (same process)          │  │
│  └──────────────┘ memory  └─────────────────────────┘  │
│         ▲                            │                  │
│         │ RDMA                       │ CPU→GPU (~20ms)  │
│         │ (~250ms)                   ▼                  │
│         │                    ┌──────────────┐           │
│         │                    │ GPU Training │           │
│         │                    └──────────────┘           │
└─────────┼──────────────────────────────────────────────┘
          │
┌─────────┼──────────────────────────────────────────────┐
│ Source Node                                            │
│         │                                              │
│  ┌──────┴──────┐                                       │
│  │ RDMA Writer │                                       │
│  └─────────────┘                                       │
└────────────────────────────────────────────────────────┘
```

## Installation

```bash
# Install rdma-core and pyverbs (system)
apt install rdma-core ibverbs-utils libibverbs-dev

# Install Python dependencies
pip install pyverbs  # or: pip install rdma-core
pip install -e .
```

## Requirements

- Python 3.9+
- PyTorch 2.0+ (for DCP)
- pyverbs (from rdma-core package)
- RDMA-capable NIC (e.g., Mellanox ConnectX)
- For GPUDirect RDMA: `nvidia-peermem` kernel module

## Quick Start

### Option 1: GPU Migration (Recommended)

**Destination Node** (where worker will migrate to):
```python
import asyncio
import torch
import torch.distributed.checkpoint as dcp
from rdma_checkpoint import CheckpointServer, LocalCheckpointReader

async def destination_worker():
    # Start checkpoint server in background (same process)
    server = CheckpointServer(host="0.0.0.0", port=13337, max_checkpoints=2)
    server_task = asyncio.create_task(server.start())

    # Initialize model
    model = MyModel().cuda()
    optimizer = torch.optim.Adam(model.parameters())

    # Train or wait for migration trigger...

    # === MIGRATION RECEIVED ===
    # Wait for checkpoint from source
    while not server.latest_checkpoint_id:
        await asyncio.sleep(0.1)

    # Load checkpoint locally (fast - ~20ms)
    state_dict = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
    reader = LocalCheckpointReader(server, checkpoint_id=server.latest_checkpoint_id)
    dcp.load(state_dict, storage_reader=reader)
    model.load_state_dict(state_dict["model"])
    optimizer.load_state_dict(state_dict["optimizer"])

    # Continue training immediately!
    for step in range(1000):
        # training loop...
        pass

asyncio.run(destination_worker())
```

**Source Node** (worker being migrated):
```python
import torch
import torch.distributed.checkpoint as dcp
from rdma_checkpoint import RDMACheckpointWriter

# Training in progress...
model = MyModel().cuda()
optimizer = torch.optim.Adam(model.parameters())

# === MIGRATION TRIGGERED ===
# Send checkpoint to destination
state_dict = {"model": model.state_dict(), "optimizer": optimizer.state_dict()}
writer = RDMACheckpointWriter(remote_host="destination_ip", remote_port=13337)
dcp.save(state_dict, storage_writer=writer)

# Source can now shut down
print(f"Migration complete: {writer.checkpoint_id}")
```

**Performance:**
- RDMA transfer: ~250ms for 300MB
- Local load: ~20ms
- **Total migration time: ~270ms**

---

### Option 2: Remote Checkpointing

**Checkpoint Server** (separate node):
```bash
python -m rdma_checkpoint.server --host 0.0.0.0 --port 13337
```

**Training Node** (save to remote):
```python
import torch
import torch.distributed.checkpoint as dcp
from rdma_checkpoint import RDMACheckpointWriter, RDMACheckpointReader

model = MyModel()
optimizer = torch.optim.Adam(model.parameters())

# Save checkpoint over RDMA
writer = RDMACheckpointWriter(remote_host="192.0.2.2", remote_port=13337)
dcp.save({"model": model.state_dict(), "optim": optimizer.state_dict()},
         storage_writer=writer)

# Load checkpoint over RDMA
reader = RDMACheckpointReader(remote_host="192.0.2.2", remote_port=13337)
state = {"model": model.state_dict(), "optim": optimizer.state_dict()}
dcp.load(state, storage_reader=reader)
```

---

### Option 3: FSDP Live Migration

**Use Case**: Migrate one worker while keeping others running (no full cluster restart)

**Scenario**: Servers A and B train with FSDP. Migrate A → C while B stays running.

**Key Features**:
- Only the migrating rank's shard is transferred (minimal traffic)
- Non-migrating workers keep their shards in GPU memory
- Uses SHARDED_STATE_DICT for efficient shard-only checkpoints
- TCPStore-based coordination for process group reform

**Architecture**:
```
Phase 1: Normal Training (A + B)
┌─────────────┐     ┌─────────────┐
│  Server A   │     │  Server B   │
│  Rank 0     │────→│  Rank 1     │
│  (shard 0)  │     │  (shard 1)  │
└─────────────┘     └─────────────┘

Phase 2: Migration (A → C, B waits)
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Server A   │     │  Server B   │     │  Server C   │
│  Save shard │     │  Unwrap FSDP│     │  Recv shard │
│  Send → C   │     │  Keep GPU   │     │  (shard 0)  │
│  Exit       │     │  Wait for C │     │  Load       │
└─────────────┘     └─────────────┘     └─────────────┘

Phase 3: Resume (B + C)
                    ┌─────────────┐     ┌─────────────┐
                    │  Server B   │     │  Server C   │
                    │  Rank 0     │────→│  Rank 1     │
                    │  (shard 1)  │     │  (shard 0)  │
                    └─────────────┘     └─────────────┘
```

**Implementation**: See `examples/fsdp_live_migration.py`

**Servers A + B - Training Mode**:
```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from rdma_checkpoint import ElasticMigrationCoordinator, LiveMigrationCoordinator

# Setup distributed training
dist.init_process_group(backend="nccl")
fsdp_model = FSDP(model)

# Install migration signal handler
signal_coordinator = ElasticMigrationCoordinator(rank=rank, world_size=2)
signal_coordinator.install_signal_handler()

live_coordinator = LiveMigrationCoordinator(
    rank=rank,
    world_size=2,
    rendezvous_host="coordinator_host",
    rendezvous_port=29501,
)

# Training loop
for batch in dataloader:
    # ... training ...

    # Check for migration signal
    migration = signal_coordinator.check_migration_triggered()
    if migration:
        if rank == 0:  # Migrating worker (A)
            live_coordinator.save_and_migrate(
                fsdp_model, optimizer,
                migration.destination_host,
                migration.destination_port,
                training_state={"step": step, "epoch": epoch}
            )
            sys.exit(0)
        else:  # Non-migrating worker (B)
            new_model, new_opt = live_coordinator.wait_and_reform(
                fsdp_model, optimizer,
                lambda: SimpleModel(hidden_size=1024),
                new_world_size=2,
                new_rank=0
            )
            fsdp_model = new_model
            optimizer = new_opt
            # Continue training with C
```

**Server C - Join Mode**:
```python
# Start checkpoint server to receive shard
server = CheckpointServer(host="0.0.0.0", port=13337)
await server.start()

# Wait for checkpoint
while len(server._checkpoints) == 0:
    await asyncio.sleep(0.5)

checkpoint_id = list(server._checkpoints.keys())[0]

# Load and join
live_coordinator = LiveMigrationCoordinator(rank=1, world_size=2)
fsdp_model, optimizer, training_state = live_coordinator.join_and_load(
    checkpoint_server=server,
    model_factory=lambda: SimpleModel(hidden_size=1024),
    checkpoint_id=checkpoint_id,
    device=torch.device("cuda:0"),
    new_world_size=2,
    new_rank=1,
)

# Start training with B
```

**Trigger Migration**:
```bash
# From any server, send SIGUSR1 to Server A's process
./tests/trigger_migration.sh <A_PID> <C_IP> 13337
```

**Benefits**:
- **Minimal Traffic**: Only one shard transferred (e.g., 150MB instead of 300MB)
- **No Full Restart**: B keeps training state in GPU memory
- **Fast Recovery**: C loads shard and joins immediately
- **No Periodic Checkpointing**: Checkpoints only created on migration

**See Also**: `tests/README.md` for full testing instructions

---

## Configuration

### Environment Variables

- `RDMA_DEVICE`: RDMA device name (e.g., `mlx5_0`)
- `RDMA_GID_INDEX`: GID index for RoCEv2 (default: 0)
- `CUDA_VISIBLE_DEVICES`: GPU selection
- `RDMA_DISABLE_GPUDIRECT`: Set to `1` to disable GPU Direct RDMA (forces staging/CPU path)
- `RDMA_VERIFY_GPUDIRECT`: Set to `1` to enable CRC32 verification of GPU Direct transfers (slow, for debugging)
- `RDMA_GPUDIRECT_CHUNK_SIZE`: Chunk size for GPU Direct transfers (default: 1MB)

### Port Configuration

The server listens on two ports:
- **RDMA port** (default: 13337): For RDMA CM connections and RDMA Write data transfer
- **TCP port** (default: RDMA port + 1 = 13338): For control messages

### Server Options

```bash
python -m rdma_checkpoint.server --help
```

Key options:
- `--host`: Bind address (default: 0.0.0.0)
- `--port`: RDMA port (default: 13337)
- `--max-checkpoints`: LRU cache size (default: 2)
- `--write-buffer-size`: Pre-allocated write buffer in bytes (default: 16GB)
- `-v, --verbose`: Enable debug logging

### Enabling GPUDirect RDMA

```bash
# Load nvidia-peermem
sudo modprobe nvidia-peermem

# Verify
lsmod | grep nvidia_peermem
```

## Testing

### Run All Tests

Run the complete test suite:

```bash
./tests/run_all_tests.sh
```

This runs:
- **Phase 1 Simple Tests**: Signal handler, migration coordinator
- **Phase 1 Integration Test**: Full SIGUSR1-triggered migration
- **Phase 2 Group Tests**: Multi-rank checkpoint groups

### Simple Server Test (Two Terminals)

Test the complete protocol flow with TCP control + RDMA Write data:

**Terminal 1 - Server:**
```bash
RDMA_DEVICE=mlx5_0 python3 -m rdma_checkpoint.server --port 13337 -v
```

**Terminal 2 - Client:**
```bash
RDMA_DEVICE=mlx5_0 python3 examples/simple_server_test.py --host <server-ip> --port 13337 --device mlx5_0
```

**Expected output:**
- Server logs: "TCP control server listening on 0.0.0.0:13338"
- Client: Connects TCP + RDMA, sends BEGIN_CHECKPOINT, receives MR_INFO
- Client: Performs RDMA Write bulk transfer (1MB test data)
- Client: Sends BATCH_COMPLETE, receives BATCH_ACK
- Client: Sends END_CHECKPOINT, receives ACK
- **SUCCESS: Full checkpoint transfer complete!**

### Migration Test (Two Terminals)

Test the migration flow with verification:

**Terminal 1 - Destination:**
```bash
python examples/test_migration_destination.py --port 13337
```

**Terminal 2 - Source:**
```bash
python examples/test_migration_source.py localhost --port 13337
```

**Expected output:**
- Source computes checksums and sends checkpoint
- Destination receives and loads immediately
- All parameters verified via SHA256 checksums
- **TEST PASSED** with performance metrics

### Demo Scripts

**Migration demo (without verification):**
```bash
# Terminal 1
python examples/migration_destination.py --port 13338

# Terminal 2
python examples/migration_source.py localhost --port 13338
```

**Single-process test:**
```bash
python examples/local_checkpoint_test.py
```

### Distributed Testing (Multi-GPU/Multi-Rank)

Test distributed training migration with multiple GPUs:

**Terminal 1 - Destination (2 GPUs):**
```bash
./examples/run_distributed_test.sh destination --nproc 2 --port 13338
```

**Terminal 2 - Source (2 GPUs):**
```bash
./examples/run_distributed_test.sh source localhost --nproc 2 --port 13338
```

**Features tested:**
- DistributedDataParallel (DDP) model checkpointing
- DistributedSampler state preservation
- Multi-rank training state synchronization
- DataLoader state with distributed data partitioning

**See `examples/DISTRIBUTED_TESTING.md` for detailed guide.**

## API Reference

### `LocalCheckpointReader` (Migration)

For loading checkpoints from a local CheckpointServer (same process):

```python
LocalCheckpointReader(
    server: CheckpointServer,   # Running server instance (same process)
    checkpoint_id: str = None,  # Checkpoint to load (latest if None)
)
```

**Use case:** Destination node in migration - loads checkpoint from local server memory.

**Performance:** ~20ms for 300MB checkpoint (single CPU→GPU copy, zero-copy from server memory)

---

### `RDMACheckpointWriter`

For sending checkpoints to a remote server:

```python
RDMACheckpointWriter(
    remote_host: str,               # Checkpoint server hostname/IP
    remote_port: int = 13337,       # Checkpoint server port
    checkpoint_id: str = None,      # Optional checkpoint identifier
    pipeline_depth: int = 32,       # Max concurrent RDMA writes
    chunk_size: int = 1024*1024,    # 1MB chunks for pipelining
    staging_buffer_size: int = 64*1024*1024,  # 64MB pinned staging buffer
)
```

**Use case:** Source node in migration, or saving to remote checkpoint server.

**Transfer path selection** (automatic):
- GPU Direct: CUDA tensors when `nvidia-peermem` available
- Staging MR: CPU tensors via pre-registered pinned memory
- CPU Copy: Fallback with per-chunk MR registration

---

### `RDMACheckpointReader`

For loading checkpoints from a remote server over network:

```python
RDMACheckpointReader(
    remote_host: str,           # Checkpoint server hostname/IP
    remote_port: int = 13337,   # Checkpoint server port
    checkpoint_id: str = None,  # Checkpoint to load (latest if None)
)
```

**Use case:** Loading from a remote checkpoint server (not for migration - use `LocalCheckpointReader` for migration).

---

### `CheckpointServer`

In-memory checkpoint server:

```python
CheckpointServer(
    host: str = "0.0.0.0",
    port: int = 13337,
    max_checkpoints: int = 2,   # Keep N most recent in memory (LRU eviction)
)
```

**Use case:**
- **Migration destination:** Run in background of training process
- **Remote checkpoint node:** Run as standalone server

## Integration with Training Frameworks

### TorchTitan (Planned)

RDMA Checkpoint is designed to integrate with [TorchTitan](https://github.com/pytorch/torchtitan) for elastic training with fast worker migration.

**Current State:**
- ✅ Core migration infrastructure complete
- ✅ PyTorch DCP-compatible readers/writers
- ✅ ~270ms migration time for 300MB checkpoints
- ✅ FSDP live migration (A→C while B stays running)
- ✅ Signal-based migration triggers (SIGUSR1)
- ⏳ TorchTitan integration pending

**Planned Integration:**

```python
# torchtitan/checkpoint.py (proposed)
from rdma_checkpoint import CheckpointServer, LocalCheckpointReader, RDMACheckpointWriter

class TorchTitanCheckpointManager:
    def __init__(self, enable_rdma_migration=True):
        if enable_rdma_migration:
            # Start checkpoint server in background
            self.server = CheckpointServer(
                host="0.0.0.0",
                port=13337,
                max_checkpoints=2
            )
            self.server_task = asyncio.create_task(self.server.start())

    def handle_worker_migration(self, source_rank, dest_rank):
        """Handle worker migration from source to destination rank."""
        if dist.get_rank() == source_rank:
            # Source: Send checkpoint via RDMA
            writer = RDMACheckpointWriter(
                remote_host=get_host_for_rank(dest_rank),
                remote_port=13337
            )
            dcp.save(self.state_dict, storage_writer=writer)

        elif dist.get_rank() == dest_rank:
            # Destination: Load from local server
            reader = LocalCheckpointReader(
                self.server,
                checkpoint_id=self.server.latest_checkpoint_id
            )
            dcp.load(self.state_dict, storage_reader=reader)
            # Continue training immediately!
```

**Benefits for TorchTitan:**
1. **No Full-Cluster Checkpoint**: Only migrating worker checkpoints, not entire cluster
2. **Sub-Second Migration**: ~270ms vs minutes for disk-based migration
3. **No Disk I/O**: Checkpoints in destination CPU DRAM, ready for immediate load
4. **Elastic Training**: Fast worker replacement for dynamic scaling and fault tolerance

**Next Steps:**
- [ ] Integrate with TorchTitan's checkpoint manager
- [x] Add elastic training coordinator integration (`ElasticMigrationCoordinator`)
- [x] Support FSDP sharded checkpoints (`LiveMigrationCoordinator`)
- [x] Add multi-GPU worker migration (see `examples/fsdp_live_migration.py`)
- [ ] Performance optimization for large models (>10GB)

### Other Frameworks

The DCP-compatible API works with any framework using PyTorch Distributed Checkpoint:
- **Megatron-LM**: Replace DCP storage backend
- **DeepSpeed**: Use with ZeRO optimizer states
- **Custom Training Scripts**: Drop-in replacement for filesystem storage

## Performance

**Benchmark Setup:**
- Model: 300MB checkpoint (SimpleModel with 1024 hidden size)
- Network: 100Gbps RDMA (GPU Direct enabled)
- GPUs: NVIDIA A100

**Results:**
- RDMA Transfer (source → destination): ~250ms
- Local Load (CPU DRAM → GPU): ~20ms
- **Total Migration Time: ~270ms**
- Disk-based checkpoint (comparison): ~5-10 seconds

**Scaling:**
- 1GB checkpoint: ~800ms
- 10GB checkpoint: ~8 seconds (vs minutes for disk)

**Transfer Path Performance:**
| Path | Throughput | CPU Usage | Notes |
|------|------------|-----------|-------|
| GPU Direct | ~12 GB/s | Minimal | Zero-copy, requires `nvidia-peermem` |
| Staging MR | ~10 GB/s | Low | One CPU copy to pinned memory |
| CPU Copy | ~8 GB/s | Higher | Per-chunk MR registration overhead |

## Roadmap

- [x] Core RDMA checkpoint protocol
- [x] PyTorch DCP integration
- [x] LocalCheckpointReader for migration
- [x] Migration test infrastructure
- [x] DataLoader state checkpointing (StatefulDataLoader)
- [x] RNG state preservation for deterministic resumption
- [x] Distributed testing (DDP with DistributedSampler)
- [x] FSDP sharded checkpoint support (live migration without full restart)
- [x] Multi-GPU worker migration (FSDP live migration A→C while B stays running)
- [x] GPU Direct RDMA (zero-copy from GPU memory)
- [x] Cross-tensor pipelining for maximum throughput
- [ ] TorchTitan integration
- [ ] Compression/deduplication for large models
- [ ] Prometheus metrics and monitoring

## License

MIT
