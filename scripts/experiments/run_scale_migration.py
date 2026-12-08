#!/usr/bin/env python3
"""
Figures 9 and 11: migrations per defragmentation and ILP solve time vs. cluster size.

Runs MonkeyTree (monkeytree_perfect) on 2-tier spine-leaf clusters of 128,
256, 512, 1024 and 2048 GPUs (64 GPUs/ToR, 16 spines, fragmentation threshold
16) with traces of the main job mix at 80% load, and parses every ILP solve
from the logs:

  Figure 9   distribution of moves per migration plan, per cluster size
             ('[MonkeyTreePerfect] ILP solved: N moves'), as % of solves
  Figure 11  average and P90 ILP solve time per cluster size
             ('[MonkeyTreePerfect] ILP solve time: X ms')

Solves over 100 s are dropped as outliers (with their move count).

Settings: 3,000 jobs per trace, 100-1,000 iterations per job, seed
cluster_size*100 + rep; --paper runs 5 reps per size (default: 1).

Output (under --output-dir, default results/scale_migration/):
  traces/gpus{N}_rep{R}.trace
  raw/gpus{N}_rep{R}_monkeytree_perfect.out
  fig09_fig11_data.json   -> python3 plots/fig09_fig11_scale_migration.py --data <this>

Usage:
    python3 scripts/experiments/run_scale_migration.py --paper
    python3 scripts/experiments/run_scale_migration.py --num-jobs 4 --sizes 128   # quick check
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from common import (MAIN_MIX, REPO_ROOT, build_binaries, generate_trace, percentile, run_all,
                    spine_cmd)

CLUSTER_SIZES = [128, 256, 512, 1024, 2048]
GPUS_PER_TOR = 64
NUM_SPINES = 16
THRESHOLD = 16
LOAD = 0.8
NUM_JOBS = 3000
MIN_ITERATIONS = 100
MAX_ITERATIONS = 1000
PAPER_REPS = 5
SYSTEM = "monkeytree_perfect"
OUTLIER_MS = 100_000  # drop solves over 100 s

SOLVE_TIME_RE = re.compile(r"\[MonkeyTreePerfect\] ILP solve time: ([\d.]+)ms")
MOVES_RE = re.compile(r"\[MonkeyTreePerfect\] ILP solved: (\d+) moves")


def parse_ilp(out_path: Path):
    """(all solve times in ms, [(solve_time_ms, num_moves)] for solves that produced moves).

    golden_spine prints 'ILP solve time' for every solve and 'ILP solved: N
    moves' right after it only when the solve found moves, so each move count
    is paired with the solve time printed just before it. A solve that finds
    no moves should not happen; the caller warns if any did."""
    times, with_moves = [], []
    last_time = None
    with open(out_path, errors="replace") as f:
        for line in f:
            m = SOLVE_TIME_RE.search(line)
            if m:
                last_time = float(m.group(1))
                times.append(last_time)
                continue
            m = MOVES_RE.search(line)
            if m and last_time is not None:
                with_moves.append((last_time, int(m.group(1))))
                last_time = None
    return times, with_moves


def summarize(raw_dir: Path, sizes, reps):
    data = {"cluster_sizes": [], "avg_solve_time_ms": [], "p90_solve_time_ms": [], "moves_by_size": {}}
    for size in sizes:
        times, moves = [], []
        for rep in range(1, reps + 1):
            path = raw_dir / f"gpus{size}_rep{rep}_{SYSTEM}.out"
            if not path.exists():
                continue
            t, tm = parse_ilp(path)
            if len(tm) != len(t):
                print(f"  WARNING: {path.name}: {len(t) - len(tm)} of {len(t)} ILP solves produced no moves")
            times += [x for x in t if x <= OUTLIER_MS]
            moves += [n for x, n in tm if x <= OUTLIER_MS]
        if not times:
            print(f"  {size} GPUs: no ILP solves")
            continue
        data["cluster_sizes"].append(size)
        data["avg_solve_time_ms"].append(sum(times) / len(times))
        data["p90_solve_time_ms"].append(percentile(times, 90))
        counts = Counter(moves)
        ks = sorted(counts)
        data["moves_by_size"][str(size)] = {
            "moves": ks, "pcts": [100.0 * counts[k] / len(moves) for k in ks]}
        print(f"  {size} GPUs: {len(times)} solves, {len(moves)} with moves")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="store_true", help=f"{PAPER_REPS} reps per cluster size")
    parser.add_argument("--reps", type=int, default=None, help="Reps per cluster size (default: 1)")
    parser.add_argument("--sizes", type=int, nargs="+", default=CLUSTER_SIZES)
    parser.add_argument("--num-jobs", type=int, default=NUM_JOBS, help=f"Jobs per trace (default: {NUM_JOBS})")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "scale_migration")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    reps = args.reps or (PAPER_REPS if args.paper else 1)

    binary = build_binaries(["golden_spine"], args.skip_build)["golden_spine"]
    trace_dir, raw_dir = args.output_dir / "traces", args.output_dir / "raw"

    runs = []
    for size in args.sizes:
        for rep in range(1, reps + 1):
            trace = trace_dir / f"gpus{size}_rep{rep}.trace"
            generate_trace(trace, load=LOAD, num_jobs=args.num_jobs, num_gpus=size, mix=MAIN_MIX,
                           min_iterations=MIN_ITERATIONS, max_iterations=MAX_ITERATIONS, seed=size * 100 + rep)
            cmd = spine_cmd(binary, trace, SYSTEM, num_gpus=size, num_spines=NUM_SPINES,
                            gpus_per_tor=GPUS_PER_TOR, threshold=THRESHOLD)
            runs.append((f"{trace.name} + {SYSTEM}", cmd, raw_dir / f"gpus{size}_rep{rep}_{SYSTEM}.out"))
    run_all(runs, args.workers)

    print("\nParsing ILP solves...")
    data = summarize(raw_dir, args.sizes, reps)
    out = args.output_dir / "fig09_fig11_data.json"
    out.write_text(json.dumps(data, indent=1))
    print(f"Wrote {out}\nPlot: python3 plots/fig09_fig11_scale_migration.py --data {out}")


if __name__ == "__main__":
    main()
