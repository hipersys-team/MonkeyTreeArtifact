#!/usr/bin/env python3
"""
Figure 14(b): P99 slowdown vs. load on a 3-tier Clos (fat-tree) topology.

1024 GPUs as 4 pods x 4 ToRs/pod x 64 GPUs/ToR, 16 aggregation switches per
pod, 16 core switches, simulated with golden_fat (all of these are its
defaults). Traces are the Figure 6 traces: the main job mix, 2,400 jobs,
1,000-5,000 iterations, same seeds, loads 0.2-1.0. MonkeyTree's threshold is
golden_fat's default (aggregation switches per pod).

--paper runs 5 reps per load (default: 1 rep, loads 0.5-1.0).

Output (under --output-dir, default results/clos_load_sweep/):
  traces/load{XX}_rep{N}.trace
  raw/load{XX}_rep{N}_{system}.out
  fig14b_data.json   -> python3 plots/fig14b_3tier_clos.py --data <this>

Usage:
    python3 scripts/experiments/run_clos_load_sweep.py --paper
    python3 scripts/experiments/run_clos_load_sweep.py --num-jobs 4 --loads 1.0   # quick check
"""

import argparse
import json
from pathlib import Path

from common import (BLOCK_SIZE, MAIN_MIX, REPO_ROOT, build_binaries, load_label, load_sweep_traces,
                    p99_by_system, run_all)

NUM_GPUS = 1024
NUM_PODS = 4
TORS_PER_POD = 4
GPUS_PER_TOR = 64
AGGS_PER_POD = 16
NUM_CORES = 16
NUM_JOBS = 2400
MIN_ITERATIONS = 1000
MAX_ITERATIONS = 5000
SYSTEMS = ["ecmp", "crux", "perfect", "sglb", "monkeytree_perfect", "monkeytree3"]
PAPER_LOADS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
LOADS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
PAPER_REPS = 5


def fat_cmd(binary, trace, system):
    # golden_fat <TRACE> <SYSTEM> <MAX_JOBS> <BLOCK_SIZE> <MAX_SLOWDOWN> <NUM_PODS> <NUM_GPUS>
    #            <THRESHOLD> <POST_MIGRATION_DELAY_US> <GPUS_PER_TOR> <TORS_PER_POD> <AGGS_PER_POD> <NUM_CORES>
    return [binary, trace, system, 0, BLOCK_SIZE, 0, NUM_PODS, NUM_GPUS, 0, 0,
            GPUS_PER_TOR, TORS_PER_POD, AGGS_PER_POD, NUM_CORES]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="store_true", help=f"{PAPER_REPS} reps, loads 0.2-1.0")
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--loads", type=float, nargs="+", default=None)
    parser.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    parser.add_argument("--num-jobs", type=int, default=NUM_JOBS, help=f"Jobs per trace (default: {NUM_JOBS})")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "clos_load_sweep")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    reps = args.reps or (PAPER_REPS if args.paper else 1)
    loads = args.loads or (PAPER_LOADS if args.paper else LOADS)

    binary = build_binaries(["golden_fat"], args.skip_build)["golden_fat"]
    raw_dir = args.output_dir / "raw"
    traces = load_sweep_traces(args.output_dir / "traces", loads, reps, num_jobs=args.num_jobs,
                               num_gpus=NUM_GPUS, mix=MAIN_MIX,
                               min_iterations=MIN_ITERATIONS, max_iterations=MAX_ITERATIONS)
    runs = [(f"{trace.name} + {system}", fat_cmd(binary, trace, system),
             raw_dir / f"load{load_label(load)}_rep{rep}_{system}.out")
            for (load, rep), trace in traces.items() for system in args.systems]
    run_all(runs, args.workers)

    data = p99_by_system(raw_dir, traces, args.systems, loads)
    out = args.output_dir / "fig14b_data.json"
    out.write_text(json.dumps(data, indent=1))
    print(f"Wrote {out}\nPlot: python3 plots/fig14b_3tier_clos.py --data {out}")


if __name__ == "__main__":
    main()
