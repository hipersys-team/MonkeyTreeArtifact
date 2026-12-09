# MonkeyTree Prototype (Figure 17)

This directory holds the testbed prototype from Section 7 of the paper: live
migration of one worker of an FSDP training job to a new machine, with the
checkpoint moved over GPUDirect RDMA. Figure 17 is the timing breakdown of
migrating one Llama3-8B worker this way.

Two pieces of code:

| Path | What it is |
|---|---|
| `src/rdma_checkpoint/` | RDMA checkpointing: PyTorch DCP `StorageWriter`/`StorageReader` that move tensors over RDMA instead of a filesystem, the receiving `CheckpointServer`, the SIGUSR1 migration trigger, and the elastic process-group coordinator |
| `pyvb/` | A patched copy of rdma-core's `pyverbs` (Python libibverbs bindings, with DMA-buf support). It adds `CMID.post_write_with_id`, which the transport uses to pipeline many RDMA writes |
| `mtree_torchtitan/` | Fork of [torchtitan](https://github.com/pytorch/torchtitan). The migration experiment is `torchtitan/experiments/migration/` (`standalone_train.py` plus launch scripts in `scripts/`) |

## The experiment

Five machines, one GPU each:

| Worker | Role | After migration |
|---|---|---|
| A | rank 0, trains | migrates away and exits |
| B, C, D | ranks 1-3, train | keep their ranks and shards |
| E | replacement, idle | receives A's checkpoint, takes over rank 0 |

A, B, C and D train a Llama3 model with FSDP. When migration is triggered,
the source (A) writes its shard of model and optimizer state over GPUDirect
RDMA into a buffer on E. All ranks then tear down the process group. E loads
the checkpoint, and a new process group forms with E as rank 0, after which
training resumes. Each worker prints a per-phase timing table
(`MIGRATION TIMING SUMMARY`) when its part of the migration is done.

## Hardware and software requirements

- 5 Linux servers, each with an NVIDIA GPU and an RDMA NIC (InfiniBand or
  RoCE) on a shared network. The paper used one A100 and one 100 Gbps
  ConnectX-5 per server. The Llama3-8B run shards the model and optimizer
  state across the 4 training GPUs.
- GPUDirect RDMA: the `nvidia-peermem` kernel module loaded on every machine
  (`lsmod | grep peermem`).
- rdma-core with its development headers (`libibverbs-dev`, `librdmacm-dev`)
  and the RDMA tools (`ibv_devinfo`, `ib_write_bw`) to check that the NICs
  work.
- CUDA and PyTorch with NCCL (the migration code uses
  `torch.distributed.checkpoint` and FSDP).

## Setup (on every machine)

1. **Copy this repository** to the same path on every machine.

2. **Install the Python packages:**

   ```
   cd rdma_writer
   pip install -e .
   pip install -r mtree_torchtitan/requirements.txt
   pip install -e mtree_torchtitan
   ```

   `standalone_train.py` finds `src/rdma_checkpoint` and torchtitan by their
   relative paths, so keep the directory layout as is.

3. **Build the patched pyverbs.** `pyvb/` replaces the `pyverbs/` directory
   of an rdma-core source tree and builds with rdma-core's CMake (it needs
   Cython):

   ```
   pip install cython
   git clone https://github.com/linux-rdma/rdma-core.git
   rm -rf rdma-core/pyverbs && cp -r rdma_writer/pyvb rdma-core/pyverbs
   cd rdma-core && ./build.sh
   export PYTHONPATH=$PWD/build/python:$PYTHONPATH
   python3 -c "from pyverbs.cmid import CMID; assert hasattr(CMID, 'post_write_with_id')"
   ```

   With an unpatched `pyverbs`, the transport falls back to unpipelined
   writes and logs a warning.

4. **Pick the RDMA device and network interface:**

   ```
   export RDMA_DEVICE=mlx5_0        # from ibv_devinfo
   export RDMA_GID_INDEX=0          # RoCE: the GID index of your RoCEv2 address (show_gids)
   export NCCL_SOCKET_IFNAME=<if>   # interface on the network the workers share
   ```

   If you don't set `NCCL_SOCKET_IFNAME`, the script uses
   `^wan0,lo,docker`, which excludes our testbed's management interface and
   loopback. Set it if your machines have other interfaces NCCL could pick
   by mistake.

5. **Fill in the worker addresses.** In
   `mtree_torchtitan/torchtitan/experiments/migration/scripts/`:

   ```
   cp testbed.env.example testbed.env
   ```

   Set `WORKER_A_IP` ... `WORKER_E_IP` to each machine's address on the RDMA
   network, and use the same file on every machine. `testbed.env` is
   gitignored. You can also export these variables instead. The scripts stop
   with an error if any is missing.

Before running the full experiment, check that RDMA works between two of the
machines, e.g. with `ib_write_bw`, or with this repo's own test:

```
# on the receiver
python3 -m rdma_checkpoint.server --port 13337 -v
# on the sender
python3 examples/simple_server_test.py --host <receiver-ip> --port 13337 --device $RDMA_DEVICE
```

## Running the migration

All commands are from
`mtree_torchtitan/torchtitan/experiments/migration/scripts/`. Settings are
environment variables (defaults: `MODEL_FLAVOR=debugmodel`,
`DTYPE=float32`, `BATCH_SIZE=4`, `SEQ_LEN=2048`, `MAX_STEPS=1000`). Every
machine must use the same values. To migrate a Llama3-8B worker, as in the
paper, set:

```
export MODEL_FLAVOR=8B DTYPE=bfloat16
```

Start with `debugmodel` first: it is small, so it is a quick way to check
the whole flow.

The training data is synthetic (random tokens), so no dataset or tokenizer
needs to be downloaded.

1. **Worker E** (replacement), so that its checkpoint server is listening:
   `./run_worker_e.sh`
2. **Workers A, B, C, D**, one per machine: `./run_worker_a.sh`,
   `./run_worker_b.sh`, `./run_worker_c.sh`, `./run_worker_d.sh`. Each
   script prints its settings and waits for Enter. Training starts once all
   four have joined.
3. **Trigger the migration** on worker A's machine, once training is
   running. Pass the PID that `run_worker_a.sh` printed (`PID: ...`):

   ```
   ./trigger_migration.sh <PID>
   ```

   This writes `/tmp/migration_config_<PID>.json` with E's address and sends
   SIGUSR1 to worker A. The destination defaults to `WORKER_E_IP`; a second
   and third argument override host and port.

A prints its timing table and exits. E receives the checkpoint, forms the
new process group with B, C and D, prints its own timing table, and training
continues.

## Other tests

`tests/distributed_4worker/` is the same 4+1-worker
migration that uses a DDP example model instead of torchtitan, and
`tests/distributed/` is a 2+1-worker version. Both read worker addresses from
a `testbed.env` in their own directory, in the same way. `README.md` in this
directory documents the `rdma_checkpoint` library itself.
