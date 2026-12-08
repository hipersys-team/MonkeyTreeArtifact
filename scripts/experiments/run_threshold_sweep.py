#!/usr/bin/env python3
"""
Figure 13: number of migrations and job slowdown vs. fragmentation threshold.

Runs one trace of pure data-parallel jobs (DP and FSDP only) through
MonkeyTree (monkeytree_perfect) on a 1024-GPU cluster with four spines, once
per fragmentation threshold 2..8, and records:

  migrations   executed migration plans ('Migration plan: X jobs, Y workers' lines)
  slowdown     average, P90 and P99 of per-job real_runtime / ideal_runtime

Settings: 1,200 jobs, 1,000-5,000 iterations per job, 100% load, 64 GPUs/ToR,
4 spines, one trace.

Output (under --output-dir, default results/threshold_sweep/):
  traces/load10_rep1.trace
  raw/load10_rep1_monkeytree_perfect_th{T}.out
  fig13_data.json   -> python3 plots/fig13_lambda_threshold.py --data <this>

Usage:
    python3 scripts/experiments/run_threshold_sweep.py
    python3 scripts/experiments/run_threshold_sweep.py --num-jobs 4 --thresholds 2 8   # quick check
"""

import argparse
import json
from pathlib import Path

from common import (DP_FSDP_MIX, REPO_ROOT, build_binaries, count_migration_plans, generate_trace,
                    job_slowdowns, load_label, load_seed, parse_trace_jobs, percentile, run_all, spine_cmd)

NUM_GPUS = 1024
GPUS_PER_TOR = 64
NUM_SPINES = 4
LOAD = 1.0
REP = 1
NUM_JOBS = 1200
MIN_ITERATIONS = 1000
MAX_ITERATIONS = 5000
THRESHOLDS = [2, 3, 4, 5, 6, 7, 8]
SYSTEM = "monkeytree_perfect"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-jobs", type=int, default=NUM_JOBS, help=f"Jobs in the trace (default: {NUM_JOBS})")
    parser.add_argument("--thresholds", type=int, nargs="+", default=THRESHOLDS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "threshold_sweep")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    binary = build_binaries(["golden_spine"], args.skip_build)["golden_spine"]
    trace_dir, raw_dir = args.output_dir / "traces", args.output_dir / "raw"
    trace = trace_dir / f"load{load_label(LOAD)}_rep{REP}.trace"
    generate_trace(trace, load=LOAD, num_jobs=args.num_jobs, num_gpus=NUM_GPUS, mix=DP_FSDP_MIX,
                   min_iterations=MIN_ITERATIONS, max_iterations=MAX_ITERATIONS, seed=load_seed(LOAD, REP))

    def out_path(th):
        return raw_dir / f"load{load_label(LOAD)}_rep{REP}_{SYSTEM}_th{th}.out"

    runs = [(f"{trace.name} + {SYSTEM} threshold={th}",
             spine_cmd(binary, trace, SYSTEM, num_gpus=NUM_GPUS, num_spines=NUM_SPINES,
                       gpus_per_tor=GPUS_PER_TOR, threshold=th),
             out_path(th)) for th in args.thresholds]
    run_all(runs, args.workers)

    jobs = parse_trace_jobs(trace)
    data = {"thresholds": [], "avg_migrations": [], "avg_slowdown": [], "p90_slowdown": [], "p99_slowdown": []}
    for th in args.thresholds:
        path = out_path(th)
        slowdowns = [row[-1] for row in job_slowdowns(path, jobs)] if path.exists() else []
        if not slowdowns:
            print(f"  threshold {th}: no completed jobs; skipped")
            continue
        data["thresholds"].append(th)
        data["avg_migrations"].append(float(count_migration_plans(path)))
        data["avg_slowdown"].append(sum(slowdowns) / len(slowdowns))
        data["p90_slowdown"].append(percentile(slowdowns, 90))
        data["p99_slowdown"].append(percentile(slowdowns, 99))

    out = args.output_dir / "fig13_data.json"
    out.write_text(json.dumps(data, indent=1))
    print(f"Wrote {out}\nPlot: python3 plots/fig13_lambda_threshold.py --data {out}")


if __name__ == "__main__":
    main()
