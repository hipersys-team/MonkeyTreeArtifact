#!/usr/bin/env python3
"""
Figure 8: slowdown vs. oversubscription ratio on a fixed 2048-GPU cluster.

Fixes total cluster size at 2048 GPUs and sweeps GPUs-per-ToR (16..256) x
number-of-spines (16..256), skipping invalid combinations where the spine
count exceeds GPUs-per-ToR (a rack can't have more uplinks than downlinks).
At each valid (GPUs/ToR, spines) point, replays the trace through five
systems (ecmp, crux, sglb, perfect, monkeytree_perfect) and records each
job's slowdown.

Traces (as in the paper): the main job mix with the largest per-type GPU
counts (e.g. FSDP up to 136 GPUs, TP-DP up to 160), 3,000 jobs, 100-1,000
iterations, 80% load. One trace per (GPUs/ToR, rep), seed
gpus_per_tor*1000 + rep, shared by every spine count at that GPUs/ToR.
MonkeyTree's threshold is the default (number of spines).

--paper runs 3 reps (default: 1).

Output (under --output-dir, default results/spine_sweep_heatmap/):
  traces/tor{G}_rep{N}.trace                           generated traces
  raw/tor{G}_spines{S}_rep{N}_{system}.out              raw golden_spine stdout
  per_job.csv                                           one row per completed job:
      system,gpus_per_tor,num_spines,rep,job_id,job_type,num_workers,
      num_iterations,ideal_us,real_runtime_us,slowdown

Run scripts/experiments/plot_spine_sweep_heatmap.py afterwards to chart it.

Usage:
    python3 scripts/experiments/run_spine_sweep_heatmap.py --paper
    python3 scripts/experiments/run_spine_sweep_heatmap.py
    python3 scripts/experiments/run_spine_sweep_heatmap.py --num-jobs 2 --gpus-per-tor 16   # quick check
"""

import argparse
import csv
from pathlib import Path

from common import (EXPERIMENTS_DIR, REPO_ROOT, SPINE_SWEEP_MIX, build_binaries, generate_trace,
                    job_slowdowns, parse_trace_jobs, run_all, spine_cmd)

NUM_GPUS = 2048
LOAD = 0.8
NUM_JOBS = 3000
MIN_ITERATIONS = 100
MAX_ITERATIONS = 1000
PAPER_REPS = 3

GPUS_PER_TOR_VALUES = [16, 32, 64, 128, 256]
NUM_SPINES_VALUES = [16, 32, 64, 128, 256]
SYSTEMS = ["ecmp", "crux", "sglb", "perfect", "monkeytree_perfect"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="store_true", help=f"Paper settings: {PAPER_REPS} reps")
    parser.add_argument("--num-jobs", type=int, default=NUM_JOBS, help=f"Jobs per trace (default: {NUM_JOBS})")
    parser.add_argument("--reps", type=int, default=None, help=f"Repetitions (default: 1; {PAPER_REPS} with --paper)")
    parser.add_argument("--gpus-per-tor", type=int, nargs="+", default=GPUS_PER_TOR_VALUES,
                        choices=GPUS_PER_TOR_VALUES, help="Subset of GPUs-per-ToR rows to run")
    parser.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    parser.add_argument("--workers", type=int, default=4, help="Parallel simulation runs (default: 4)")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "spine_sweep_heatmap")
    parser.add_argument("--skip-build", action="store_true", help="Reuse the existing target/release binary")
    args = parser.parse_args()
    reps = args.reps or (PAPER_REPS if args.paper else 1)

    binary = build_binaries(["golden_spine"], args.skip_build)["golden_spine"]
    trace_dir, raw_dir = args.output_dir / "traces", args.output_dir / "raw"
    combos = [(tor, spines) for tor in args.gpus_per_tor for spines in NUM_SPINES_VALUES if spines <= tor]

    # ---- 1. Traces: one per (GPUs/ToR, rep) -----------------------------------
    print(f"\nGenerating traces: {len(args.gpus_per_tor)} GPUs/ToR values x {reps} rep(s), "
          f"{args.num_jobs} jobs each, load={LOAD}...")
    traces = {}
    for tor in args.gpus_per_tor:
        for rep in range(1, reps + 1):
            seed = tor * 1000 + rep
            traces[(tor, rep)] = trace_dir / f"tor{tor}_rep{rep}.trace"
            generate_trace(traces[(tor, rep)], load=LOAD, num_jobs=args.num_jobs, num_gpus=NUM_GPUS,
                           mix=SPINE_SWEEP_MIX, min_iterations=MIN_ITERATIONS,
                           max_iterations=MAX_ITERATIONS, seed=seed)
            print(f"  {traces[(tor, rep)].name} (seed={seed})")

    # ---- 2. Run every (topology, rep, system) ---------------------------------
    def out_path(tor, spines, rep, system):
        return raw_dir / f"tor{tor}_spines{spines}_rep{rep}_{system}.out"

    runs = [(f"tor={tor} spines={spines} rep={rep} + {system}",
             spine_cmd(binary, traces[(tor, rep)], system, num_gpus=NUM_GPUS, num_spines=spines,
                       gpus_per_tor=tor),
             out_path(tor, spines, rep, system))
            for tor, spines in combos for rep in range(1, reps + 1) for system in args.systems]
    run_all(runs, args.workers)

    # ---- 3. Per-job slowdowns ------------------------------------------------
    print("\nParsing results and computing per-job slowdown...")
    csv_path = args.output_dir / "per_job.csv"
    rows_written = 0
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "system", "gpus_per_tor", "num_spines", "rep", "job_id", "job_type",
            "num_workers", "num_iterations", "ideal_us", "real_runtime_us", "slowdown",
        ])
        for tor, spines in combos:
            for rep in range(1, reps + 1):
                trace_jobs = parse_trace_jobs(traces[(tor, rep)])
                for system in args.systems:
                    path = out_path(tor, spines, rep, system)
                    if not path.exists():
                        continue
                    for job_id, job_type, nw, iters, ideal, real_us, slowdown in job_slowdowns(path, trace_jobs):
                        writer.writerow([system, tor, spines, rep, job_id, job_type, nw, iters,
                                         f"{ideal:.2f}", real_us, f"{slowdown:.6f}"])
                        rows_written += 1

    print(f"Wrote {rows_written} per-job rows to {csv_path}")
    print(f"\nDone. Next: python3 {EXPERIMENTS_DIR / 'plot_spine_sweep_heatmap.py'} --input {csv_path}")


if __name__ == "__main__":
    main()
