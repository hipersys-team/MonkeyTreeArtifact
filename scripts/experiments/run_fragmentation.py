#!/usr/bin/env python3
"""
Figure 7: cluster-wide and per-rack fragmentation over time.

Runs one trace per load (0.7, 0.8, 0.9, 1.0) of pure data-parallel jobs (DP
and FSDP only) through ECMP, Crux and MonkeyTree on a 1024-GPU cluster with
three uplinks (spines) per rack, then extracts the ring-weighted
fragmentation time series from the logged placements
(extract_fragmentation_data.py).

Settings (the defaults): 1,200 jobs per trace, 1,000-5,000 iterations per job,
64 GPUs/ToR, 3 spines, MonkeyTree threshold = default (number of spines).

Output (under --output-dir, default results/fragmentation/):
  traces/load{XX}_rep1.trace
  raw/load{XX}_rep1_{system}.out
  fig07_fragmentation_data.json     -> python3 plots/fig07_fragmentation.py --data <this>

Usage:
    python3 scripts/experiments/run_fragmentation.py
    python3 scripts/experiments/run_fragmentation.py --num-jobs 4 --loads 1.0   # quick check
"""

import argparse
import json
from pathlib import Path

from common import (DP_FSDP_MIX, REPO_ROOT, build_binaries, generate_trace, load_label,
                    load_seed, run_all, spine_cmd)
from extract_fragmentation_data import SYSTEMS, extract

NUM_GPUS = 1024
GPUS_PER_TOR = 64
NUM_SPINES = 3
LOADS = [0.7, 0.8, 0.9, 1.0]
REP = 1
NUM_JOBS = 1200
MIN_ITERATIONS = 1000
MAX_ITERATIONS = 5000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-jobs", type=int, default=NUM_JOBS, help=f"Jobs per trace (default: {NUM_JOBS})")
    parser.add_argument("--loads", type=float, nargs="+", default=LOADS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "fragmentation")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    num_jobs = args.num_jobs

    binary = build_binaries(["golden_spine"], args.skip_build)["golden_spine"]
    trace_dir, raw_dir = args.output_dir / "traces", args.output_dir / "raw"

    runs = []
    for load in args.loads:
        trace = trace_dir / f"load{load_label(load)}_rep{REP}.trace"
        generate_trace(trace, load=load, num_jobs=num_jobs, num_gpus=NUM_GPUS, mix=DP_FSDP_MIX,
                       min_iterations=MIN_ITERATIONS, max_iterations=MAX_ITERATIONS, seed=load_seed(load, REP))
        for system in SYSTEMS:
            cmd = spine_cmd(binary, trace, system, num_gpus=NUM_GPUS, num_spines=NUM_SPINES,
                            gpus_per_tor=GPUS_PER_TOR)
            runs.append((f"{trace.name} + {system}", cmd, raw_dir / f"load{load_label(load)}_rep{REP}_{system}.out"))
    run_all(runs, args.workers)

    print("\nExtracting fragmentation time series...")
    data = extract(raw_dir, trace_dir, args.loads, SYSTEMS, REP)
    out = args.output_dir / "fig07_fragmentation_data.json"
    out.write_text(json.dumps(data))
    print(f"Wrote {out}\nPlot: python3 plots/fig07_fragmentation.py --data {out}")


if __name__ == "__main__":
    main()
