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
cargo build --release --bin golden_spine
```

`PKG_CONFIG_PATH` lets the build find CBC. The `-rpath` flag lets the binary find CBC's shared libraries when it runs. Keep both variables set in any shell where you run `cargo` (the experiment scripts call `cargo build` unless given `--skip-build`).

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
| Repetitions per load | 5 (per-job slowdowns pooled across reps) | 1 |
| Loads | 0.1-1.0 | 0.5-1.0 (all systems are at 1.000 below 0.6) |
| Trace seed | `load*10*1000 + rep` (e.g. load 0.7, rep 3 -> 7003) | same |
| Fragmentation threshold | default (= number of spines) | same |

`--num-jobs`, `--reps`, `--loads` and `--systems` override individual settings, e.g. `--paper --systems ecmp monkeytree_perfect`, or `--num-jobs 1 --reps 1 --loads 1.0` for a seconds-long check that every system runs.

## Spine Sweep Heatmap Experiment
This experiment varies the oversubscription ratio by iterating over the number of spine switches and the number of GPUs per ToR. Results are written to `results/spine_sweep_heatmap/`.

```
pip install -r scripts/requirements.txt

python3 scripts/experiments/run_spine_sweep_heatmap.py --num-jobs 1000
python3 scripts/experiments/run_spine_sweep_heatmap.py

python3 scripts/experiments/plot_spine_sweep_heatmap.py
```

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
