#!/usr/bin/env python3
"""
Figure 14(a): P99 slowdown vs. load on a rail-optimized topology.

1024 GPUs as 8 pods x 16 blocks/pod x 8 GPUs/block, 2 spines (two uplinks
per rail), simulated with golden_rail. Traces use TP jobs only (no MoE, pure
DP or FSDP): 2,400 jobs, 1,000-5,000 iterations, loads 0.1-1.0. MonkeyTree
runs with fragmentation threshold 16; the other systems use golden_rail's
defaults.

--paper runs 5 reps per load (default: 1 rep, loads 0.5-1.0).

Output (under --output-dir, default results/rail_load_sweep/):
  traces/load{XX}_rep{N}.trace
  raw/load{XX}_rep{N}_{system}.out
  fig14a_data.json   -> python3 plots/fig14a_rail_optimized.py --data <this>

Usage:
    python3 scripts/experiments/run_rail_load_sweep.py --paper
    python3 scripts/experiments/run_rail_load_sweep.py --num-jobs 4 --loads 1.0   # quick check
"""

import argparse
import json
from pathlib import Path

from common import (BLOCK_SIZE, PAPER_LOADS, RAIL_MIX, REPO_ROOT, build_binaries, load_label,
                    load_sweep_traces, p99_by_system, run_all)

NUM_GPUS = 1024
NUM_PODS = 8
BLOCKS_PER_POD = 16
GPUS_PER_BLOCK = 8
NUM_SPINES = 2
MONKEYTREE_THRESHOLD = 16
NUM_JOBS = 2400
MIN_ITERATIONS = 1000
MAX_ITERATIONS = 5000
SYSTEMS = ["ecmp", "crux", "perfect", "sglb", "monkeytree_perfect"]
LOADS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
PAPER_REPS = 5


def rail_cmd(binary, trace, system):
    # golden_rail <TRACE> <SYSTEM> <MAX_JOBS> <BLOCK_SIZE> <MAX_SLOWDOWN> <NUM_SPINES> <NUM_GPUS>
    #             <THRESHOLD> <POST_MIGRATION_DELAY_US> <BLOCKS_PER_POD> <NUM_PODS> <GPUS_PER_BLOCK>
    threshold = MONKEYTREE_THRESHOLD if system.startswith("monkeytree") else 0
    return [binary, trace, system, 0, BLOCK_SIZE, 0, NUM_SPINES, NUM_GPUS, threshold, 0,
            BLOCKS_PER_POD, NUM_PODS, GPUS_PER_BLOCK]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="store_true", help=f"{PAPER_REPS} reps, loads 0.1-1.0")
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--loads", type=float, nargs="+", default=None)
    parser.add_argument("--systems", nargs="+", default=SYSTEMS, choices=SYSTEMS)
    parser.add_argument("--num-jobs", type=int, default=NUM_JOBS, help=f"Jobs per trace (default: {NUM_JOBS})")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "rail_load_sweep")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    reps = args.reps or (PAPER_REPS if args.paper else 1)
    loads = args.loads or (PAPER_LOADS if args.paper else LOADS)

    binary = build_binaries(["golden_rail"], args.skip_build)["golden_rail"]
    raw_dir = args.output_dir / "raw"
    traces = load_sweep_traces(args.output_dir / "traces", loads, reps, num_jobs=args.num_jobs,
                               num_gpus=NUM_GPUS, mix=RAIL_MIX,
                               min_iterations=MIN_ITERATIONS, max_iterations=MAX_ITERATIONS)
    runs = [(f"{trace.name} + {system}", rail_cmd(binary, trace, system),
             raw_dir / f"load{load_label(load)}_rep{rep}_{system}.out")
            for (load, rep), trace in traces.items() for system in args.systems]
    run_all(runs, args.workers)

    data = p99_by_system(raw_dir, traces, args.systems, loads)
    out = args.output_dir / "fig14a_data.json"
    out.write_text(json.dumps(data, indent=1))
    print(f"Wrote {out}\nPlot: python3 plots/fig14a_rail_optimized.py --data {out}")


if __name__ == "__main__":
    main()
