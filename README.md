# MonkeyTree Artifact

## Compile
Install Rust & Cargo (Rust 1.90 or newer). The repository does not require anything unusual other than a sufficiently up-to-date version of COIN-OR CBC. Install it, along with `pkg-config`, from conda-forge into an activated Conda environment:

```
conda install -c conda-forge coin-or-cbc pkg-config
```

Use the `coin-or-cbc` package. The older `coincbc` package can be stuck at an outdated CBC version that may fail to solve.

Compiling the project (with the Conda environment activated, so `$CONDA_PREFIX` is set):
```
export PKG_CONFIG_PATH=$CONDA_PREFIX/lib/pkgconfig
export RUSTFLAGS="-C link-arg=-L$CONDA_PREFIX/lib -C link-arg=-Wl,-rpath,$CONDA_PREFIX/lib"
cargo build --release --bin golden_spine --bin golden_rail --bin golden_fat
```

`golden_spine` simulates the 2-tier spine-leaf topology used by most experiments, `golden_rail` the rail-optimized topology (Figure 14a) and `golden_fat` the 3-tier Clos (Figure 14b). `PKG_CONFIG_PATH` lets the build find CBC. The `-rpath` flag lets the binary find CBC's shared libraries when it runs. Keep both variables set in any shell where you run `cargo` (the experiment scripts call `cargo build` unless given `--skip-build`).

## Load vs. Slowdown Experiment (Figure 6)
The first main result varies the load and measures the slowdown values of traces of jobs across different systems. The driver runs the eight simulated systems of Figure 6: `ecmp`, `crux`, `perfect`, `sglb`, `monkeytree_perfect` (MonkeyTree), `monkeytree_ecmp`, `monkeytree_crux` and `monkeytree_sglb`. The figure's ninth line, full-bisection packet spraying, has slowdown 1.0 by construction, so it is drawn as a reference line rather than simulated. Results are written to `results/load_vs_slowdown/`.
```
pip install -r scripts/requirements.txt

# Default: 2,400-job traces, 1 rep, loads 0.5-1.0
python3 scripts/experiments/run_load_vs_slowdown.py

# Settings used for the paper's Figure 6 (much slower)
python3 scripts/experiments/run_load_vs_slowdown.py --paper

python3 scripts/experiments/plot_load_vs_slowdown.py
```

Settings behind Figure 6 (`--paper`):

| Setting | Paper (`--paper`) | Default |
|---|---|---|
| Topology | 1024 GPUs: 16 ToRs x 64 GPUs/ToR, 16 spines, 400 Gbps links, 8-GPU blocks | same |
| Jobs per trace | 2,400 | same |
| Iterations per job | uniform in 1,000-5,000 | same |
| Repetitions per load | 5 (per-job slowdowns pooled across reps) | 1 |
| Loads | 0.1-1.0 | 0.5-1.0 (all systems are at 1.000 below 0.6) |
| Trace seed | `load*10*1000 + rep` (e.g. load 0.7, rep 3 -> 7003) | same |
| Fragmentation threshold | default (= number of spines) | same |

`--num-jobs`, `--reps`, `--loads` and `--systems` override individual settings, e.g. `--paper --systems ecmp monkeytree_perfect`, or `--num-jobs 1 --reps 1 --loads 1.0` for a seconds-long check that every system runs.

## Starting From a Saved Cluster Placement
`golden_spine` can start a run from a saved cluster placement (its 11th argument, `INITIAL_SNAPSHOT`) instead of an empty cluster. The jobs in the file arrive at t=0 on exactly the GPUs listed for them, and are admitted before any trace job arriving at the same time. Trace job ids are shifted above the file's ids.

By default, MonkeyTree systems (every system name starting with `monkeytree`) do not keep the saved placement: they re-pack its jobs contiguously from GPU 0 in job-id order, so they start fully defragmented. Other systems keep the placement as saved. Add the `_nocompact` suffix to the system name (e.g. `monkeytree_perfect_nocompact`) to make a MonkeyTree system keep the saved placement too. The paper's Figure 16 runs use `_nocompact` for every MonkeyTree system (`run_ep_dominated.py` does this).

`golden_spine` logs the full cluster placement after every scheduling, completion and migration; `scripts/experiments/harvest_placements.py` turns one of those logged placements into such a file for Figure 16 (see "Other Figures").

## Other Figures (7, 9, 11-16)
Each of these has a driver in `scripts/experiments/` that generates the traces, runs the simulator and writes the data file its plot script reads. Plot a driver's output with `--data`, which writes `<figure>_regenerated.pdf` next to the paper version; without `--data` the plot scripts draw the paper's numbers.

| Figure | Driver | Plot |
|---|---|---|
| 7 | `run_fragmentation.py` | `plots/fig07_fragmentation.py --data results/fragmentation/fig07_fragmentation_data.json` |
| 9, 11 | `run_scale_migration.py --paper` | `plots/fig09_fig11_scale_migration.py --data results/scale_migration/fig09_fig11_data.json` |
| 10 | Figure 6 runs (`run_load_vs_slowdown.py --paper`) | `plots/fig10_ilp_solve_time_boxplot.py --from-logs results/load_vs_slowdown/raw` |
| 12 | Figure 6 runs, then `extract_migration_durations.py` | `plots/fig12_migration_duration_cdf.py --data results/load_vs_slowdown/fig12_migration_duration_data.json` |
| 13 | `run_threshold_sweep.py` | `plots/fig13_lambda_threshold.py --data results/threshold_sweep/fig13_data.json` |
| 14a | `run_rail_load_sweep.py --paper` | `plots/fig14a_rail_optimized.py --data results/rail_load_sweep/fig14a_data.json` |
| 14b | `run_clos_load_sweep.py --paper` | `plots/fig14b_3tier_clos.py --data results/clos_load_sweep/fig14b_data.json` |
| 15 | `run_scheduler_ablation.py --paper` | `plots/fig15_scheduler_ablation.py --data results/scheduler_ablation/fig15_data.json` |
| 16 | Figure 6 runs at load 1.0, then `run_ep_dominated.py --paper` | `plots/fig16_ep_dominated.py --data results/ep_dominated/fig16_data.json` |

As with Figure 6, drivers with repetitions default to 1 rep (and loads 0.5-1.0 for load sweeps) and take `--paper` for the paper's settings; `--num-jobs`, `--loads` and similar options shrink a run for a quick check, e.g. `--num-jobs 2 --loads 1.0`. Very small runs never fragment the cluster enough to trigger a migration, so their migration and ILP data come out empty.

Settings behind each figure (all use 400 Gbps links and 8-GPU blocks; slowdown is a job's real runtime over its congestion-free runtime, pooled over reps):

| Figure | Topology | Workload | Sweep | Reps |
|---|---|---|---|---|
| 7 | spine-leaf, 1024 GPUs, 64 GPUs/ToR, 3 spines | DP/FSDP jobs only (`llama2_70b_fsdp`, `llama3_70b_fsdp`, `gpt_7b_dp`, `gpt_13b_dp`, equal weights), 1,200 jobs, 1,000-5,000 iterations | loads 0.7-1.0; ECMP, Crux, MonkeyTree | 1 |
| 9, 11 | spine-leaf, 64 GPUs/ToR, 16 spines, threshold 16 | Figure 6 mix, 3,000 jobs, 100-1,000 iterations, 80% load, seed `size*100 + rep` | 128, 256, 512, 1024, 2048 GPUs; MonkeyTree | 5 |
| 10, 12 | Figure 6 runs (`monkeytree_perfect`; Figure 12 uses rep 1, loads 0.7-1.0) | | | |
| 13 | spine-leaf, 1024 GPUs, 64 GPUs/ToR, 4 spines | Figure 7's DP/FSDP mix, 1,200 jobs, 1,000-5,000 iterations, 100% load | thresholds 2-8; MonkeyTree | 1 |
| 14a | rail-optimized, 1024 GPUs (8 pods x 16 blocks x 8 GPUs), 2 spines; MonkeyTree threshold 16 | TP jobs only (`llama2_70b_tp_dp` 100, `llama2_70b_tp_dp_pp_2` 25, `llama2_70b_tp_dp_pp_4` 25, `llama3_70b_tp_dp` 100), 2,400 jobs, 1,000-5,000 iterations | loads 0.1-1.0 | 5 |
| 14b | 3-tier Clos, 1024 GPUs (4 pods x 4 ToRs x 64 GPUs), 16 aggregation switches/pod, 16 cores | the Figure 6 traces | loads 0.2-1.0 | 5 |
| 15 | spine-leaf, 512 GPUs, 64 GPUs/ToR, 16 spines | Figure 6 mix with larger jobs (e.g. FSDP up to 80 GPUs, TP-DP up to 128), 2,400 jobs, 1,000-5,000 iterations | loads 0.1-1.0; MonkeyTree with block (best-fit), FIFO and random placement | 5 |
| 16 | spine-leaf, 1024 GPUs, 64 GPUs/ToR, threshold 2 | 100 `seq16k` (EP-dominated) jobs, equal weights, 100-1,000 iterations, 100% load, seed `6000 + rep`, starting from placements sampled from the Figure 6 runs at 100% load | 2-16 spines | 5 |

Figure 16's starting placements (Sec. 6.9) come from `harvest_placements.py`, which `run_ep_dominated.py` calls: it takes the middle logged placement of each Figure 6 run at load 1.0 and remaps its jobs onto the 16- and 32-GPU `seq16k` job types. ECMP, Crux, Perfect and SGLB start from ECMP placements; the MonkeyTree systems start from MonkeyTree placements and run with `_nocompact` (below), so the sampled placement is kept.

Unless noted, MonkeyTree's fragmentation threshold is the simulator's default (the number of uplinks per ToR), and traces use Figure 6's seed scheme.

## Spine Sweep Heatmap Experiment (Figure 8)
This experiment varies the oversubscription ratio on a 2048-GPU cluster by iterating over the number of GPUs per ToR (16-256) and the number of spine switches (16-256, up to the number of GPUs per ToR), for ECMP, Crux, SGLB, Perfect and MonkeyTree. Results are written to `results/spine_sweep_heatmap/`.

```
pip install -r scripts/requirements.txt

# Default: the paper's traces, 1 rep
python3 scripts/experiments/run_spine_sweep_heatmap.py

# Settings used for the paper's Figure 8 (much slower)
python3 scripts/experiments/run_spine_sweep_heatmap.py --paper

python3 scripts/experiments/plot_spine_sweep_heatmap.py
```

Settings behind Figure 8 (`--paper`): the Figure 6 job mix with larger per-type GPU counts (`llama2_70b_fsdp` 16-136, `llama2_70b_tp_dp` and `llama3_70b_tp_dp` up to 160, `llama2_70b_tp_dp_pp_4` 64 or 128), 3,000 jobs per trace, 100-1,000 iterations per job, 80% load, MonkeyTree threshold = number of spines, 3 reps (default: 1). One trace per GPUs-per-ToR value and rep, seed `gpus_per_tor*1000 + rep`, shared by every spine count at that GPUs-per-ToR. `--num-jobs`, `--reps`, `--gpus-per-tor` and `--systems` shrink a run, e.g. `--num-jobs 2 --gpus-per-tor 16` for a quick check.

## Prototype (Figure 17)

The testbed prototype from Section 7 (live migration of a torchtitan FSDP worker over GPUDirect RDMA) is in `rdma_writer/`. It needs 5 GPU servers with RDMA NICs. [`rdma_writer/PROTOTYPE.md`](rdma_writer/PROTOTYPE.md) covers the hardware, setup, and how to run the migration on your own testbed.

## Paper Figures
Each script reproduces one figure from the paper, and writes its image file into `plots/` alongside the script.

```
pip install -r plots/requirements.txt

for f in plots/fig*.py; do python3 "$f"; done
```

Figure 10 (ILP solve time) plots the paper's measured solve times by default. To plot solve times from your own run of the load-vs-slowdown experiment above:
```
python3 plots/fig10_ilp_solve_time_boxplot.py --from-logs results/load_vs_slowdown/raw
```
See `plots/README.md` for details.
