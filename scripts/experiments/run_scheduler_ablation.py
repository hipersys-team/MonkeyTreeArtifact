#!/usr/bin/env python3
"""
Figure 15: migrations performed by MonkeyTree under three front-end schedulers.

Runs MonkeyTree (monkeytree_perfect) on a 512-GPU 2-tier spine-leaf cluster
(64 GPUs/ToR, 16 spines) with golden_spine's three placement schedulers:
block (best-fit, the default used everywhere else), fifo (first-fit) and
random. Records the number of executed migration plans per run
('Migration plan: X jobs, Y workers' lines), averaged over reps.

Traces: the main job mix with larger per-type GPU counts (e.g. FSDP up to 80
GPUs, TP-DP up to 128), 2,400 jobs, 1,000-5,000 iterations, loads 0.1-1.0,
same seeds as Figure 6.

--paper runs 5 reps per load (default: 1 rep, loads 0.5-1.0).

Output (under --output-dir, default results/scheduler_ablation/):
  traces/load{XX}_rep{N}.trace
  raw/load{XX}_rep{N}_monkeytree_perfect_{scheduler}.out
  fig15_data.json   -> python3 plots/fig15_scheduler_ablation.py --data <this>

Usage:
    python3 scripts/experiments/run_scheduler_ablation.py --paper
    python3 scripts/experiments/run_scheduler_ablation.py --num-jobs 4 --loads 1.0   # quick check
"""

import argparse
import json
from pathlib import Path

from common import (LARGE_JOBS_MIX, PAPER_LOADS, REPO_ROOT, build_binaries, count_migration_plans,
                    load_label, load_sweep_traces, run_all, spine_cmd)

NUM_GPUS = 512
GPUS_PER_TOR = 64
NUM_SPINES = 16
NUM_JOBS = 2400
MIN_ITERATIONS = 1000
MAX_ITERATIONS = 5000
SCHEDULERS = ["block", "fifo", "random"]
SYSTEM = "monkeytree_perfect"
LOADS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
PAPER_REPS = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="store_true", help=f"{PAPER_REPS} reps, loads 0.1-1.0")
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--loads", type=float, nargs="+", default=None)
    parser.add_argument("--schedulers", nargs="+", default=SCHEDULERS, choices=SCHEDULERS)
    parser.add_argument("--num-jobs", type=int, default=NUM_JOBS, help=f"Jobs per trace (default: {NUM_JOBS})")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "scheduler_ablation")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    reps = args.reps or (PAPER_REPS if args.paper else 1)
    loads = args.loads or (PAPER_LOADS if args.paper else LOADS)

    binary = build_binaries(["golden_spine"], args.skip_build)["golden_spine"]
    raw_dir = args.output_dir / "raw"
    traces = load_sweep_traces(args.output_dir / "traces", loads, reps, num_jobs=args.num_jobs,
                               num_gpus=NUM_GPUS, mix=LARGE_JOBS_MIX,
                               min_iterations=MIN_ITERATIONS, max_iterations=MAX_ITERATIONS)

    def out_path(load, rep, sched):
        return raw_dir / f"load{load_label(load)}_rep{rep}_{SYSTEM}_{sched}.out"

    runs = [(f"{trace.name} + {SYSTEM} scheduler={sched}",
             spine_cmd(binary, trace, SYSTEM, num_gpus=NUM_GPUS, num_spines=NUM_SPINES,
                       gpus_per_tor=GPUS_PER_TOR, scheduler=sched),
             out_path(load, rep, sched))
            for (load, rep), trace in traces.items() for sched in args.schedulers]
    failed = set(run_all(runs, args.workers))

    # Average over the reps that completed; failed runs are left out (the paper
    # excluded two random-scheduler reps that hit a migration-planner panic).
    migrations = {}
    for sched in args.schedulers:
        row = []
        for load in loads:
            counts = [count_migration_plans(out_path(load, rep, sched)) for rep in range(1, reps + 1)
                      if out_path(load, rep, sched).exists()
                      and f"load{load_label(load)}_rep{rep}.trace + {SYSTEM} scheduler={sched}" not in failed]
            row.append(sum(counts) / len(counts) if counts else None)
        migrations[sched] = row

    out = args.output_dir / "fig15_data.json"
    out.write_text(json.dumps({"loads": loads, "migrations": migrations}, indent=1))
    print(f"Wrote {out}\nPlot: python3 plots/fig15_scheduler_ablation.py --data {out}")


if __name__ == "__main__":
    main()
