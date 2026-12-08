#!/usr/bin/env python3
"""
Figure 6: load vs. slowdown on a fixed topology.

Sweeps offered load on a fixed 1024-GPU cluster (16 spines, 64 GPUs/ToR,
8-GPU blocks), replays the resulting job-arrival trace through the eight
simulated systems of paper Figure 6 (ecmp, crux, perfect, sglb,
monkeytree_perfect, monkeytree_ecmp, monkeytree_crux, monkeytree_sglb), and
records each job's slowdown (actual duration / congestion-free ideal
duration). Figure 6's ninth line, full-bisection packet spraying, is
congestion-free by construction (slowdown == 1.0), so it is not simulated; the
plot script draws it as a reference line.

The raw logs of these runs also feed Figure 10 (plots/fig10_*.py --from-logs),
Figure 12 (extract_migration_durations.py) and the starting placements of
Figure 16 (run_ep_dominated.py).

Output (under --output-dir, default results/load_vs_slowdown/):
  traces/load{XX}_rep{N}.trace       generated traces
  raw/load{XX}_rep{N}_{system}.out   raw golden_spine stdout per run
  per_job.csv                        one row per completed job:
      system,load,rep,job_id,job_type,num_workers,num_iterations,
      ideal_us,real_runtime_us,slowdown

Run scripts/experiments/plot_load_vs_slowdown.py afterwards to chart it.

Usage:
    python3 scripts/experiments/run_load_vs_slowdown.py
    python3 scripts/experiments/run_load_vs_slowdown.py --num-jobs 10   # quick smoke test
    python3 scripts/experiments/run_load_vs_slowdown.py --reps 3 --workers 4
    python3 scripts/experiments/run_load_vs_slowdown.py --systems ecmp monkeytree_perfect
    python3 scripts/experiments/run_load_vs_slowdown.py --paper   # Figure 6 settings (slow!)

Traces have 2,400 jobs of 1,000-5,000 iterations each, as in the paper.
Defaults (1 rep, loads 0.5-1.0) keep the run short; --paper switches to the
rest of the settings behind the paper's Figure 6: 5 reps, loads 0.1-1.0. Any
explicit --reps / --loads still overrides the preset.
"""

import argparse
import csv
from pathlib import Path

from common import (MAIN_MIX, PAPER_LOADS, REPO_ROOT, EXPERIMENTS_DIR, build_binaries,
                    generate_trace, job_slowdowns, load_label, load_seed, parse_trace_jobs,
                    run_all, spine_cmd)

# Fixed topology
NUM_GPUS = 1024
GPUS_PER_TOR = 64
NUM_SPINES = 16

# The eight simulated systems of paper Figure 6 (golden_spine system names).
# "monkeytree_ecmp" is plotted as "MonkeyTree-ECMP"; golden_spine also accepts
# the alias "monkeytree" for it.
SYSTEMS = [
    "ecmp", "crux", "perfect", "sglb",
    "monkeytree_perfect", "monkeytree_ecmp", "monkeytree_crux", "monkeytree_sglb",
]
# Systems only start to diverge once the cluster is fairly loaded; below
# ~50% there's rarely enough contention to distinguish routing/placement
# strategies (every system's slowdown is 1.000 at loads 0.1-0.5 in Figure 6),
# so by default we skip the low-load range to save simulation time.
LOADS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# Settings that produced paper Figure 6.
NUM_JOBS = 2400  # jobs per trace, as in the paper
MIN_ITERATIONS = 1000
MAX_ITERATIONS = 5000
PAPER_REPS = 5   # selected with --paper (with loads 0.1-1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="store_true",
                        help=f"Use the paper's Figure 6 settings: {PAPER_REPS} reps, loads 0.1-1.0")
    parser.add_argument("--num-jobs", type=int, default=NUM_JOBS, help=f"Jobs per trace (default: {NUM_JOBS})")
    parser.add_argument("--reps", type=int, default=None, help="Repetitions per load level (default: 1)")
    parser.add_argument("--loads", type=float, nargs="+", default=None,
                        help="Load levels to sweep (default: 0.5 0.6 ... 1.0)")
    parser.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS,
                        help="Subset of systems to run (default: all eight)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel simulation runs (default: 4)")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "load_vs_slowdown")
    parser.add_argument("--skip-build", action="store_true", help="Reuse the existing target/release binary")
    args = parser.parse_args()
    if args.reps is None:
        args.reps = PAPER_REPS if args.paper else 1
    if args.loads is None:
        args.loads = PAPER_LOADS if args.paper else LOADS
    systems = args.systems

    trace_dir = args.output_dir / "traces"
    raw_dir = args.output_dir / "raw"
    binary = build_binaries(["golden_spine"], args.skip_build)["golden_spine"]

    # ---- 1. Generate traces -----------------------------------------------
    print(f"\nGenerating traces: {len(args.loads)} loads x {args.reps} rep(s), {args.num_jobs} jobs each...")
    trace_paths = {}  # (load, rep) -> Path
    for load in args.loads:
        for rep in range(1, args.reps + 1):
            # Seed depends only on (load, rep), so a given trace is identical
            # whichever subset of loads is swept.
            seed = load_seed(load, rep)
            trace_path = trace_dir / f"load{load_label(load)}_rep{rep}.trace"
            generate_trace(trace_path, load=load, num_jobs=args.num_jobs, num_gpus=NUM_GPUS, mix=MAIN_MIX,
                           min_iterations=MIN_ITERATIONS, max_iterations=MAX_ITERATIONS, seed=seed)
            trace_paths[(load, rep)] = trace_path
            print(f"  {trace_path.name} (load={load}, seed={seed})")

    # ---- 2. Run all (trace, system) combinations ---------------------------
    def out_path(load, rep, system):
        return raw_dir / f"load{load_label(load)}_rep{rep}_{system}.out"

    runs = []
    for (load, rep), trace_path in trace_paths.items():
        for system in systems:
            cmd = spine_cmd(binary, trace_path, system, num_gpus=NUM_GPUS,
                            num_spines=NUM_SPINES, gpus_per_tor=GPUS_PER_TOR)
            runs.append((f"{trace_path.name} + {system}", cmd, out_path(load, rep, system)))
    run_all(runs, args.workers)

    # ---- 3. Parse results and compute per-job slowdown ---------------------
    print("\nParsing results and computing per-job slowdown...")
    csv_path = args.output_dir / "per_job.csv"
    rows_written = 0
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "system", "load", "rep", "job_id", "job_type", "num_workers",
            "num_iterations", "ideal_us", "real_runtime_us", "slowdown",
        ])
        for (load, rep), trace_path in trace_paths.items():
            trace_jobs = parse_trace_jobs(trace_path)
            for system in systems:
                path = out_path(load, rep, system)
                if not path.exists():
                    continue
                for job_id, job_type, nw, iters, ideal, real_us, slowdown in job_slowdowns(path, trace_jobs):
                    writer.writerow([system, load, rep, job_id, job_type, nw, iters,
                                     f"{ideal:.2f}", real_us, f"{slowdown:.6f}"])
                    rows_written += 1

    print(f"Wrote {rows_written} per-job rows to {csv_path}")
    print(f"\nDone. Next: python3 {EXPERIMENTS_DIR / 'plot_load_vs_slowdown.py'} --input {csv_path}")


if __name__ == "__main__":
    main()
