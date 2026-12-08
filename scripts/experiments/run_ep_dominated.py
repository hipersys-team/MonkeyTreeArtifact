#!/usr/bin/env python3
"""
Figure 16: EP-dominated workloads -- mean and P99 slowdown vs. number of spines.

Sec. 6.9: traces of 100 EP-dominated (All-to-All heavy) seq16k jobs at 100%
load on a 1024-GPU spine-leaf cluster (64 GPUs/ToR) with 2-16 spines, each
run starting from a placement sampled from a normal (Figure 6) run:

  ecmp, crux, perfect, sglb         start from ECMP placements
  monkeytree_perfect, monkeytree_sglb  start from MonkeyTree placements, run as
                                    *_nocompact so golden_spine keeps the
                                    sampled placement instead of re-packing it

Fragmentation threshold 2. Slowdown is real_runtime / ideal_runtime pooled
over all jobs (preloaded and trace) and over reps.

Steps:
  1. harvest_placements.py turns the middle placement of each Figure 6 run
     at load 1.0 (rep N, ecmp / monkeytree_perfect) into a seq16k snapshot.
     Those Figure 6 runs must exist first:
       python3 scripts/experiments/run_load_vs_slowdown.py --loads 1.0 --reps 5 \\
           --systems ecmp monkeytree_perfect
  2. Generate the seq16k traces (100 jobs, 100-1,000 iterations, the five
     seq16k types equally likely; seed 6000 + rep).
  3. Run every (spines, rep, system) and pool the slowdowns.

--paper runs 5 reps (default: 1).

Output (under --output-dir, default results/ep_dominated/):
  initial_states/{ecmp,monkeytree}/load10_rep{N}.snapshot
  traces/load10_rep{N}.trace
  raw/spines{S}/load10_rep{N}_{system}.out
  fig16_data.json   -> python3 plots/fig16_ep_dominated.py --data <this>

Usage:
    python3 scripts/experiments/run_ep_dominated.py --paper
    python3 scripts/experiments/run_ep_dominated.py --num-jobs 1 --spines 16   # quick check
"""

import argparse
import json
import re
from pathlib import Path

from common import (REPO_ROOT, SEQ16K_MIX, BANDWIDTH_BPS, build_binaries, generate_trace,
                    parse_completions, parse_snapshot_jobs, parse_trace_jobs, percentile, run_all, spine_cmd)
from harvest_placements import harvest

NUM_GPUS = 1024
GPUS_PER_TOR = 64
SPINES = [2, 4, 6, 8, 10, 12, 14, 16]
THRESHOLD = 2
LOAD = 1.0
LOAD_LABEL = "10"
NUM_JOBS = 100
MIN_ITERATIONS = 100
MAX_ITERATIONS = 1000
SEED_BASE = 6000  # seq16k traces: load index 6 in the 0.5-1.0 sweep, times 1000, plus rep
PAPER_REPS = 5

# system -> (placements to start from, golden_spine system name)
SYSTEMS = {
    "ecmp": ("ecmp", "ecmp"),
    "crux": ("ecmp", "crux"),
    "perfect": ("ecmp", "perfect"),
    "sglb": ("ecmp", "sglb"),
    "monkeytree_perfect": ("monkeytree", "monkeytree_perfect_nocompact"),
    "monkeytree_sglb": ("monkeytree", "monkeytree_sglb_nocompact"),
}
SEED_SOURCES = {"ecmp": "ecmp", "monkeytree": "monkeytree_perfect"}  # placements -> Figure 6 system


def ideal_duration_us(kind, num_workers, num_iterations, bw_bps=BANDWIDTH_BPS):
    """Congestion-free duration of a seq16k job from its YAML (compute + All-to-All
    + strided ring + AllReduce per iteration), as the paper's Figure 16 analysis
    computed it."""
    content = (REPO_ROOT / "jobs" / f"{kind}.yaml").read_text()
    n = num_workers
    bw_Bps = bw_bps / 8
    compute_us = 0
    m = re.search(r'!compute\s*\n\s*duration_us:\s*(\d+)', content)
    if m:
        compute_us = int(m.group(1))
    m = re.search(r'!all_to_all_ring\s*\n\s*total_size_bytes:\s*(\d+)', content)
    a2a_bytes = int(m.group(1)) if m else 0
    a2a_us = (a2a_bytes / (n * bw_Bps) * 1e6) if (a2a_bytes > 0 and n > 1) else 0
    sr_us = 0
    m = re.search(r'!strided_ring\s*\n\s*stride:\s*(\d+)\s*\n\s*model_size_bytes:\s*(\d+)', content)
    if m:
        stride, sr_model = int(m.group(1)), int(m.group(2))
        if stride > 0 and sr_model > 0 and n > stride:
            rs = n // stride
            if rs > 1:
                sr_us = 2 * (rs - 1) / rs * sr_model / bw_Bps * 1e6
    ar_us = 0
    if '!all_reduce' in content:
        m = re.search(r'^model_size_bytes:\s*(\d+)', content, re.MULTILINE)
        if m and n > 1:
            ar_us = 2.0 * (n - 1) / n * int(m.group(1)) / bw_Bps * 1e6
    return (compute_us + a2a_us + sr_us + ar_us) * num_iterations


def all_job_slowdowns(out_path: Path, snapshot: Path, trace: Path):
    """real_runtime / ideal for every completed job, preloaded and trace. golden_spine
    keeps snapshot ids and shifts trace ids above the largest snapshot id."""
    jobs = dict(parse_snapshot_jobs(snapshot))
    offset = max(jobs) + 1 if jobs else 0
    for idx, info in parse_trace_jobs(trace).items():
        jobs[idx + offset] = info
    slowdowns = []
    for job_id, real_us in parse_completions(out_path).items():
        if job_id in jobs:
            ideal = ideal_duration_us(*jobs[job_id])
            if ideal > 0:
                slowdowns.append(real_us / ideal)
    return slowdowns


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="store_true", help=f"{PAPER_REPS} reps")
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--spines", type=int, nargs="+", default=SPINES)
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    parser.add_argument("--num-jobs", type=int, default=NUM_JOBS, help=f"Jobs per trace (default: {NUM_JOBS})")
    parser.add_argument("--source-raw-dir", type=Path, default=REPO_ROOT / "results" / "load_vs_slowdown" / "raw",
                        help="raw/ directory of the Figure 6 runs to sample placements from")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "ep_dominated")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()
    reps = list(range(1, (args.reps or (PAPER_REPS if args.paper else 1)) + 1))

    # 1. Starting placements from the Figure 6 runs.
    needed = {SYSTEMS[s][0] for s in args.systems}
    missing = [args.source_raw_dir / f"load{LOAD_LABEL}_rep{r}_{SEED_SOURCES[k]}.out" for k in needed for r in reps]
    missing = [p for p in missing if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing Figure 6 runs to sample starting placements from:\n  "
            + "\n  ".join(str(p) for p in missing)
            + f"\nRun first:\n  python3 scripts/experiments/run_load_vs_slowdown.py --loads 1.0 --reps {len(reps)}"
              f" --systems {' '.join(sorted(SEED_SOURCES[k] for k in needed))}")
    snapshots = {kind: harvest(args.source_raw_dir, SEED_SOURCES[kind], LOAD_LABEL, reps,
                               args.output_dir / "initial_states" / kind) for kind in sorted(needed)}

    # 2. Traces.
    traces = {}
    for rep in reps:
        traces[rep] = args.output_dir / "traces" / f"load{LOAD_LABEL}_rep{rep}.trace"
        generate_trace(traces[rep], load=LOAD, num_jobs=args.num_jobs, num_gpus=NUM_GPUS, mix=SEQ16K_MIX,
                       min_iterations=MIN_ITERATIONS, max_iterations=MAX_ITERATIONS, seed=SEED_BASE + rep)

    # 3. Runs.
    binary = build_binaries(["golden_spine"], args.skip_build)["golden_spine"]

    def out_path(spines, rep, system):
        return args.output_dir / "raw" / f"spines{spines}" / f"load{LOAD_LABEL}_rep{rep}_{SYSTEMS[system][1]}.out"

    runs = []
    for spines in args.spines:
        for rep in reps:
            for system in args.systems:
                kind, sim_name = SYSTEMS[system]
                cmd = spine_cmd(binary, traces[rep], sim_name, num_gpus=NUM_GPUS, num_spines=spines,
                                gpus_per_tor=GPUS_PER_TOR, threshold=THRESHOLD, snapshot=snapshots[kind][rep])
                runs.append((f"spines={spines} {traces[rep].name} + {sim_name}", cmd, out_path(spines, rep, system)))
    run_all(runs, args.workers)

    mean, p99 = {}, {}
    for system in args.systems:
        kind = SYSTEMS[system][0]
        mean[system], p99[system] = [], []
        for spines in args.spines:
            vals = []
            for rep in reps:
                path = out_path(spines, rep, system)
                if path.exists():
                    vals += all_job_slowdowns(path, snapshots[kind][rep], traces[rep])
            mean[system].append(sum(vals) / len(vals) if vals else None)
            p99[system].append(percentile(vals, 99) if vals else None)

    out = args.output_dir / "fig16_data.json"
    out.write_text(json.dumps({"spines": args.spines, "mean": mean, "p99": p99}, indent=1))
    print(f"Wrote {out}\nPlot: python3 plots/fig16_ep_dominated.py --data {out}")


if __name__ == "__main__":
    main()
