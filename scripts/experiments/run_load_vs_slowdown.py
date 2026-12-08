#!/usr/bin/env python3
"""
Experiment 1: load vs. slowdown on a fixed topology.

Sweeps offered load on a fixed 1024-GPU cluster (16 spines, 64 GPUs/ToR,
8-GPU blocks), replays the resulting job-arrival trace through the eight
simulated systems of paper Figure 6 (ecmp, crux, perfect, sglb,
monkeytree_perfect, monkeytree_ecmp, monkeytree_crux, monkeytree_sglb), and
records each job's slowdown (actual duration / congestion-free ideal
duration). Figure 6's ninth line, full-bisection packet spraying, is
congestion-free by construction (slowdown == 1.0), so it is not simulated; the
plot script draws it as a reference line.

This is pure orchestration of pieces that already exist in the repo -- it
does not modify any core simulator or scheduler code:
  - scripts/generate_trace.py     synthesizes the job-arrival traces
  - target/release/golden_spine   runs one trace through one system
  - scripts/job_loader.py         supplies the per-job-type formulas used
                                   to recompute each job's ideal duration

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

Traces have 2,400 jobs, as in the paper. Defaults (1 rep, loads 0.5-1.0) keep
the run short; --paper switches to the rest of the settings behind the paper's
Figure 6: 5 reps, loads 0.1-1.0. Any explicit --reps / --loads still overrides
the preset.
"""

import argparse
import csv
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

EXPERIMENTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = EXPERIMENTS_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent

sys.path.insert(0, str(SCRIPTS_DIR))
from job_loader import load_job_definitions          # noqa: E402
from generate_trace import compute_job_duration_us    # noqa: E402

# ---------------------------------------------------------------------------
# Fixed topology (must match the golden_spine invocation below)
# ---------------------------------------------------------------------------
NUM_GPUS = 1024
GPUS_PER_TOR = 64
NUM_SPINES = 16
BLOCK_SIZE = 8
BANDWIDTH_BPS = 400e9  # 400 Gbps; hard-coded inside golden_spine too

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

# Settings that produced paper Figure 6 (selected with --paper).
PAPER_LOADS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
PAPER_REPS = 5
NUM_JOBS = 2400  # jobs per trace, as in the paper

# Realistic 10-job-type mix + per-type GPU counts, matching
# scripts/generate_worker_traces.sh in the research repo.
JOB_TYPES = [
    "llama2_70b_fsdp", "gpt_oss_20b_dp_moe", "llama2_70b_tp_dp",
    "llama2_70b_tp_dp_pp_2", "llama2_70b_tp_dp_pp_4", "llama3_70b_fsdp",
    "llama3_70b_tp_dp", "gpt_oss_120b_dp_moe", "gpt_7b_dp", "gpt_13b_dp",
]
JOB_WEIGHTS = [25.0, 1.0, 100.0, 25.0, 25.0, 25.0, 100.0, 1.0, 25.0, 25.0]
DEFAULT_GPU_COUNTS = [16, 24, 32]
JOB_GPU_COUNTS = {
    "llama2_70b_fsdp": [16, 24, 32],
    "gpt_oss_20b_dp_moe": [16],
    "llama2_70b_tp_dp": [16, 32],
    "llama2_70b_tp_dp_pp_2": [32, 48, 64],
    "llama2_70b_tp_dp_pp_4": [64],
    "llama3_70b_tp_dp": [16, 32],
    "gpt_oss_120b_dp_moe": [16],
}
MIN_ITERATIONS = 100
MAX_ITERATIONS = 1000

JOB_COMPLETE_RE = re.compile(
    r"JobComplete (\d+) submit=(\d+) schedule=(\d+) complete=(\d+) "
    r"wait=(\d+)us real_runtime=(\d+)us total_runtime=(\d+)us"
)


def load_label(load: float) -> str:
    return f"{int(round(load * 10)):02d}"


def build_binary() -> Path:
    binary = REPO_ROOT / "target" / "release" / "golden_spine"
    print("Building golden_spine (cargo build --release --bin golden_spine)...")
    subprocess.run(
        ["cargo", "build", "--release", "--bin", "golden_spine"],
        cwd=REPO_ROOT, check=True,
    )
    if not binary.exists():
        raise RuntimeError(f"Build finished but binary not found at {binary}")
    return binary


def generate_trace(load: float, rep: int, num_jobs: int, seed: int, out_path: Path) -> None:
    cmd = [
        sys.executable, str(SCRIPTS_DIR / "generate_trace.py"),
        "--output", str(out_path),
        "--load", str(load),
        "--num-jobs", str(num_jobs),
        "--num-gpus", str(NUM_GPUS),
        "--bandwidth", str(BANDWIDTH_BPS),
        "--job-types", *JOB_TYPES,
        "--job-weights", *[str(w) for w in JOB_WEIGHTS],
        "--gpu-counts", *[str(g) for g in DEFAULT_GPU_COUNTS],
        "--job-gpu-counts", *[f"{t}:{','.join(str(c) for c in cs)}" for t, cs in JOB_GPU_COUNTS.items()],
        "--min-iterations", str(MIN_ITERATIONS),
        "--max-iterations", str(MAX_ITERATIONS),
        "--seed", str(seed),
        "--quiet",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def run_simulation(binary: str, trace_path: str, system: str, out_path: str) -> dict:
    """Run one (trace, system) pair through golden_spine, saving raw stdout."""
    # golden_spine <TRACE> <SYSTEM> <MAX_JOBS> <BLOCK_SIZE> <MAX_SLOWDOWN>
    #              <NUM_SPINES> <NUM_GPUS> <THRESHOLD> <POST_MIGRATION_DELAY_US>
    #              <GPUS_PER_TOR> [INITIAL_SNAPSHOT] [SCHEDULER]
    cmd = [
        binary, trace_path, system,
        "0",                    # max_jobs: load all
        str(BLOCK_SIZE),
        "0",                    # max_slowdown: no cap
        str(NUM_SPINES),
        str(NUM_GPUS),
        "0",                    # threshold: default to num_spines
        "0",                    # post_migration_delay_us: none
        str(GPUS_PER_TOR),
    ]
    with open(out_path, "w") as f:
        result = subprocess.run(cmd, cwd=REPO_ROOT, stdout=f, stderr=subprocess.STDOUT, text=True)
    return {"trace_path": trace_path, "system": system, "success": result.returncode == 0}


def parse_trace_jobs(trace_path: Path):
    """job_id -> (job_type, num_workers, num_iterations), 0-indexed by line order."""
    lines = trace_path.read_text().splitlines()
    n = int(lines[0])
    jobs = {}
    for job_id, line in enumerate(lines[1:1 + n]):
        _arrival, job_type, num_workers, num_iterations = line.split()
        jobs[job_id] = (job_type, int(num_workers), int(num_iterations))
    return jobs


def parse_completions(out_path: Path):
    """job_id -> real_runtime_us, from JobComplete lines in golden_spine's stdout."""
    completions = {}
    for line in out_path.read_text(errors="replace").splitlines():
        m = JOB_COMPLETE_RE.search(line)
        if m:
            job_id = int(m.group(1))
            real_runtime_us = int(m.group(6))
            completions[job_id] = real_runtime_us
    return completions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", action="store_true",
                        help=f"Use the paper's Figure 6 settings: "
                             f"{PAPER_REPS} reps, loads 0.1-1.0")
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
    trace_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    binary = str(REPO_ROOT / "target" / "release" / "golden_spine") if args.skip_build else str(build_binary())

    # ---- 1. Generate traces -----------------------------------------------
    print(f"\nGenerating traces: {len(args.loads)} loads x {args.reps} rep(s), {args.num_jobs} jobs each...")
    trace_paths = {}  # (load, rep) -> Path
    for load in args.loads:
        # Seed depends only on (load, rep), so a given trace is identical
        # whichever subset of loads is swept: load 0.1 -> seeds 1001.., load 0.5 -> 5001.., etc.
        load_idx = int(round(load * 10)) - 1
        for rep in range(1, args.reps + 1):
            seed = (load_idx + 1) * 1000 + rep
            trace_path = trace_dir / f"load{load_label(load)}_rep{rep}.trace"
            generate_trace(load, rep, args.num_jobs, seed, trace_path)
            trace_paths[(load, rep)] = trace_path
            print(f"  {trace_path.name} (load={load}, seed={seed})")

    # ---- 2. Run all (trace, system) combinations ---------------------------
    jobs = []
    for (load, rep), trace_path in trace_paths.items():
        for system in systems:
            out_path = raw_dir / f"load{load_label(load)}_rep{rep}_{system}.out"
            jobs.append((trace_path, system, out_path))

    print(f"\nRunning {len(jobs)} simulations ({len(systems)} systems x {len(trace_paths)} traces) "
          f"with {args.workers} worker(s)...")
    completed, failed = 0, 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_simulation, binary, str(t), s, str(o)): (t, s)
            for t, s, o in jobs
        }
        for future in as_completed(futures):
            trace_path, system = futures[future]
            completed += 1
            result = future.result()
            status = "OK" if result["success"] else "FAILED"
            if not result["success"]:
                failed += 1
            print(f"  [{completed}/{len(jobs)}] {status} {trace_path.name} + {system}")

    if failed:
        print(f"\nWARNING: {failed}/{len(jobs)} simulation runs failed. Check raw/*.out for details.")

    # ---- 3. Parse results and compute per-job slowdown ---------------------
    print("\nParsing results and computing per-job slowdown...")
    job_definitions = load_job_definitions()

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
                out_path = raw_dir / f"load{load_label(load)}_rep{rep}_{system}.out"
                if not out_path.exists():
                    continue
                completions = parse_completions(out_path)
                for job_id, real_runtime_us in completions.items():
                    if job_id not in trace_jobs:
                        continue  # shouldn't happen with no initial snapshot
                    job_type, num_workers, num_iterations = trace_jobs[job_id]
                    job_def = job_definitions.get(job_type)
                    if job_def is None:
                        continue
                    ideal_us = compute_job_duration_us(job_def, num_workers, num_iterations, BANDWIDTH_BPS)
                    if ideal_us <= 0:
                        continue
                    slowdown = real_runtime_us / ideal_us
                    writer.writerow([
                        system, load, rep, job_id, job_type, num_workers,
                        num_iterations, f"{ideal_us:.2f}", real_runtime_us, f"{slowdown:.6f}",
                    ])
                    rows_written += 1

    print(f"Wrote {rows_written} per-job rows to {csv_path}")
    print(f"\nDone. Next: python3 {EXPERIMENTS_DIR / 'plot_load_vs_slowdown.py'} "
          f"--input {csv_path}")


if __name__ == "__main__":
    main()
