"""
Shared helpers for the experiment drivers in scripts/experiments/.

Each driver generates job-arrival traces with scripts/generate_trace.py, runs
them through one of the simulator binaries (golden_spine, golden_rail,
golden_fat), and turns the raw stdout into the data a plot script in plots/
reads. This module holds the pieces they share: the job mixes, trace
generation, building and running the binaries in parallel, and parsing
JobComplete lines into per-job slowdowns.
"""

import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

EXPERIMENTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = EXPERIMENTS_DIR.parent
REPO_ROOT = SCRIPTS_DIR.parent
PLOTS_DIR = REPO_ROOT / "plots"

sys.path.insert(0, str(SCRIPTS_DIR))
from job_loader import load_job_definitions          # noqa: E402
from generate_trace import compute_job_duration_us    # noqa: E402

BANDWIDTH_BPS = 400e9  # 400 Gbps; hard-coded inside the simulator binaries too
BLOCK_SIZE = 8         # GPUs per server

# ---------------------------------------------------------------------------
# Job mixes. Each is the set of generate_trace.py arguments that picks job
# types, their relative weights and their GPU counts.
# ---------------------------------------------------------------------------

# The main workload (Figures 6, 10, 12, 14b): all ten job types.
MAIN_MIX = {
    "job_types": [
        "llama2_70b_fsdp", "gpt_oss_20b_dp_moe", "llama2_70b_tp_dp",
        "llama2_70b_tp_dp_pp_2", "llama2_70b_tp_dp_pp_4", "llama3_70b_fsdp",
        "llama3_70b_tp_dp", "gpt_oss_120b_dp_moe", "gpt_7b_dp", "gpt_13b_dp",
    ],
    "job_weights": [25.0, 1.0, 100.0, 25.0, 25.0, 25.0, 100.0, 1.0, 25.0, 25.0],
    "gpu_counts": [16, 24, 32],
    "job_gpu_counts": {
        "llama2_70b_fsdp": [16, 24, 32],
        "gpt_oss_20b_dp_moe": [16],
        "llama2_70b_tp_dp": [16, 32],
        "llama2_70b_tp_dp_pp_2": [32, 48, 64],
        "llama2_70b_tp_dp_pp_4": [64],
        "llama3_70b_tp_dp": [16, 32],
        "gpt_oss_120b_dp_moe": [16],
    },
}

# The main mix with the larger per-type GPU counts (Figure 15, 512 GPUs).
LARGE_JOBS_MIX = {
    **MAIN_MIX,
    "job_gpu_counts": {
        "llama2_70b_fsdp": [16, 24, 32, 48, 56, 64, 72, 80],
        "gpt_oss_20b_dp_moe": [16],
        "llama2_70b_tp_dp": [16, 32, 64, 128],
        "llama2_70b_tp_dp_pp_2": [32, 48, 64],
        "llama2_70b_tp_dp_pp_4": [64],
        "llama3_70b_tp_dp": [16, 32, 64, 128],
        "gpt_oss_120b_dp_moe": [16],
    },
}

# The main mix with the largest per-type GPU counts (Figure 8, 2048 GPUs).
SPINE_SWEEP_MIX = {
    **MAIN_MIX,
    "job_gpu_counts": {
        "llama2_70b_fsdp": [16, 24, 32, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136],
        "gpt_oss_20b_dp_moe": [16],
        "llama2_70b_tp_dp": [16, 32, 64, 128, 160],
        "llama2_70b_tp_dp_pp_2": [32, 48, 64],
        "llama2_70b_tp_dp_pp_4": [64, 128],
        "llama3_70b_tp_dp": [16, 32, 64, 128, 160],
        "gpt_oss_120b_dp_moe": [16],
    },
}

# Pure data-parallel jobs, DP and FSDP only (Figures 7 and 13).
DP_FSDP_MIX = {
    "job_types": ["llama2_70b_fsdp", "llama3_70b_fsdp", "gpt_7b_dp", "gpt_13b_dp"],
    "job_weights": [1.0, 1.0, 1.0, 1.0],
    "gpu_counts": [16, 24, 32],
    "job_gpu_counts": {"llama2_70b_fsdp": [16, 24, 32]},
}

# TP jobs only, no MoE / pure DP / FSDP (Figure 14a, rail-optimized).
RAIL_MIX = {
    "job_types": ["llama2_70b_tp_dp", "llama2_70b_tp_dp_pp_2", "llama2_70b_tp_dp_pp_4", "llama3_70b_tp_dp"],
    "job_weights": [100.0, 25.0, 25.0, 100.0],
    "gpu_counts": [16, 32],
    "job_gpu_counts": {
        "llama2_70b_tp_dp": [16, 32],
        "llama2_70b_tp_dp_pp_2": [32, 48, 64],
        "llama2_70b_tp_dp_pp_4": [64],
        "llama3_70b_tp_dp": [16, 32],
    },
}

# EP-dominated synthetic MoE jobs, each type at a fixed GPU count (Figure 16).
SEQ16K_MIX = {
    "job_types": [
        "seq16k/gpt_120b_32gpu", "seq16k/gpt_20b_16gpu", "seq16k/gpt_20b_32gpu",
        "seq16k/qwen3_a3b_16gpu", "seq16k/qwen3_a3b_32gpu",
    ],
    "job_weights": [1.0, 1.0, 1.0, 1.0, 1.0],
    "gpu_counts": [16, 32],
    "job_gpu_counts": {
        "seq16k/gpt_120b_32gpu": [32], "seq16k/gpt_20b_16gpu": [16], "seq16k/gpt_20b_32gpu": [32],
        "seq16k/qwen3_a3b_16gpu": [16], "seq16k/qwen3_a3b_32gpu": [32],
    },
}

PAPER_LOADS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def load_label(load: float) -> str:
    """0.7 -> '07', 1.0 -> '10' (used in trace / output file names)."""
    return f"{int(round(load * 10)):02d}"


def load_seed(load: float, rep: int) -> int:
    """Trace seed used by the paper's load sweeps: load 0.1 -> 1001.., 0.7 -> 7001..
    (load index in 0.1..1.0, times 1000, plus rep)."""
    return int(round(load * 10)) * 1000 + rep


def percentile(values, p):
    """Percentile with linear interpolation (numpy's default), as the paper's analysis used."""
    return float(np.percentile(values, p))


# ---------------------------------------------------------------------------
# Traces
# ---------------------------------------------------------------------------

def generate_trace(out_path: Path, *, load: float, num_jobs: int, num_gpus: int, mix: dict,
                   min_iterations: int, max_iterations: int, seed: int) -> None:
    cmd = [
        sys.executable, str(SCRIPTS_DIR / "generate_trace.py"),
        "--output", str(out_path),
        "--load", str(load),
        "--num-jobs", str(num_jobs),
        "--num-gpus", str(num_gpus),
        "--bandwidth", str(BANDWIDTH_BPS),
        "--job-types", *mix["job_types"],
        "--job-weights", *[str(w) for w in mix["job_weights"]],
        "--gpu-counts", *[str(g) for g in mix["gpu_counts"]],
        "--min-iterations", str(min_iterations),
        "--max-iterations", str(max_iterations),
        "--seed", str(seed),
        "--quiet",
    ]
    if mix.get("job_gpu_counts"):
        cmd += ["--job-gpu-counts",
                *[f"{t}:{','.join(str(c) for c in cs)}" for t, cs in mix["job_gpu_counts"].items()]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def parse_trace_jobs(trace_path: Path):
    """job_id -> (job_type, num_workers, num_iterations), 0-indexed by line order."""
    lines = Path(trace_path).read_text().splitlines()
    n = int(lines[0])
    jobs = {}
    for job_id, line in enumerate(lines[1:1 + n]):
        _arrival, job_type, num_workers, num_iterations = line.split()
        jobs[job_id] = (job_type, int(num_workers), int(num_iterations))
    return jobs


def parse_snapshot_jobs(snapshot_path: Path):
    """job_id -> (job_type, num_workers, num_iterations) from an initial-state snapshot."""
    lines = Path(snapshot_path).read_text().splitlines()
    n = int(lines[0])
    jobs = {}
    for line in lines[1:1 + n]:
        lhs, rhs = line.split(":", 1)
        parts = rhs.split()
        jobs[int(lhs)] = (parts[1], int(parts[0]), int(parts[2]))
    return jobs


# ---------------------------------------------------------------------------
# Simulator binaries
# ---------------------------------------------------------------------------

def build_binaries(names, skip_build: bool):
    """Build (unless skip_build) and return {name: path} for the given binaries."""
    if not skip_build:
        for name in names:
            print(f"Building {name} (cargo build --release --bin {name})...")
            subprocess.run(["cargo", "build", "--release", "--bin", name], cwd=REPO_ROOT, check=True)
    paths = {}
    for name in names:
        path = REPO_ROOT / "target" / "release" / name
        if not path.exists():
            raise SystemExit(f"Binary not found: {path}. Build it first (see README) or drop --skip-build.")
        paths[name] = str(path)
    return paths


def _run_one(cmd, out_path):
    with open(out_path, "w") as f:
        result = subprocess.run(cmd, cwd=REPO_ROOT, stdout=f, stderr=subprocess.STDOUT, text=True)
    return result.returncode


def run_all(runs, workers: int, skip_existing: bool = False):
    """Run [(label, cmd, out_path)] with a process pool, writing each run's stdout
    to out_path. Returns the labels of failed runs."""
    todo = []
    for label, cmd, out_path in runs:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        if skip_existing and Path(out_path).exists() and Path(out_path).stat().st_size > 0:
            continue
        todo.append((label, [str(c) for c in cmd], str(out_path)))
    print(f"\nRunning {len(todo)} simulations with {workers} worker(s)"
          + (f" ({len(runs) - len(todo)} already done)" if len(todo) < len(runs) else "") + "...")
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_run_one, cmd, out): label for label, cmd, out in todo}
        for i, future in enumerate(as_completed(futures), 1):
            label = futures[future]
            ok = future.result() == 0
            if not ok:
                failed.append(label)
            print(f"  [{i}/{len(todo)}] {'OK' if ok else 'FAILED'} {label}")
    if failed:
        print(f"\nWARNING: {len(failed)} run(s) failed; see their .out files.")
    return failed


def spine_cmd(binary, trace, system, *, num_gpus, num_spines, gpus_per_tor, threshold=0,
              snapshot=None, scheduler=None):
    """golden_spine <TRACE> <SYSTEM> <MAX_JOBS> <BLOCK_SIZE> <MAX_SLOWDOWN> <NUM_SPINES>
    <NUM_GPUS> <THRESHOLD> <POST_MIGRATION_DELAY_US> <GPUS_PER_TOR> [SNAPSHOT] [SCHEDULER]

    threshold 0 = default (number of spines); post-migration delay 0 = the
    simulator's built-in 10 s."""
    cmd = [binary, trace, system, 0, BLOCK_SIZE, 0, num_spines, num_gpus, threshold, 0, gpus_per_tor]
    if snapshot is not None or scheduler is not None:
        cmd.append(snapshot if snapshot is not None else "none")
    if scheduler is not None:
        cmd.append(scheduler)
    return cmd


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

JOB_COMPLETE_RE = re.compile(
    r"JobComplete (\d+) submit=(\d+) schedule=(\d+) complete=(\d+) "
    r"wait=(\d+)us real_runtime=(\d+)us total_runtime=(\d+)us"
)
MIGRATION_PLAN_RE = re.compile(r"Migration plan: (\d+) jobs, (\d+) workers")


def parse_completions(out_path: Path):
    """job_id -> real_runtime_us, from the JobComplete lines of a run's stdout."""
    completions = {}
    with open(out_path, errors="replace") as f:
        for line in f:
            m = JOB_COMPLETE_RE.search(line)
            if m:
                completions[int(m.group(1))] = int(m.group(6))
    return completions


_JOB_DEFINITIONS = None


def ideal_us(job_type: str, num_workers: int, num_iterations: int) -> float:
    """Congestion-free duration of a job, as generate_trace.py computes it."""
    global _JOB_DEFINITIONS
    if _JOB_DEFINITIONS is None:
        _JOB_DEFINITIONS = load_job_definitions()
    return compute_job_duration_us(_JOB_DEFINITIONS[job_type], num_workers, num_iterations, BANDWIDTH_BPS)


def job_slowdowns(out_path: Path, jobs: dict):
    """[(job_id, job_type, num_workers, num_iterations, ideal_us, real_runtime_us, slowdown)]
    for every completed job in `jobs` (job_id -> (type, workers, iterations))."""
    rows = []
    for job_id, real_us in parse_completions(out_path).items():
        if job_id not in jobs:
            continue
        job_type, num_workers, num_iterations = jobs[job_id]
        ideal = ideal_us(job_type, num_workers, num_iterations)
        if ideal <= 0:
            continue
        rows.append((job_id, job_type, num_workers, num_iterations, ideal, real_us, real_us / ideal))
    return rows


def count_migration_plans(out_path: Path) -> int:
    """Number of executed migration plans ('Migration plan: X jobs, Y workers' lines)."""
    count = 0
    with open(out_path, errors="replace") as f:
        for line in f:
            if MIGRATION_PLAN_RE.search(line):
                count += 1
    return count


# ---------------------------------------------------------------------------
# Load sweeps (Figures 14a, 14b): P99 slowdown per (system, load), pooled over reps
# ---------------------------------------------------------------------------

def load_sweep_traces(trace_dir: Path, loads, reps, *, num_jobs, num_gpus, mix,
                      min_iterations, max_iterations):
    """Generate load{XX}_rep{N}.trace for every (load, rep); return {(load, rep): path}."""
    traces = {}
    for load in loads:
        for rep in range(1, reps + 1):
            path = trace_dir / f"load{load_label(load)}_rep{rep}.trace"
            generate_trace(path, load=load, num_jobs=num_jobs, num_gpus=num_gpus, mix=mix,
                           min_iterations=min_iterations, max_iterations=max_iterations,
                           seed=load_seed(load, rep))
            traces[(load, rep)] = path
    return traces


def p99_by_system(raw_dir: Path, traces: dict, systems, loads):
    """{"loads": [...], "p99": {system: [P99 per load]}}: per-job real slowdowns pooled
    over reps. Loads with no completed jobs for a system get null."""
    p99 = {}
    for system in systems:
        row = []
        for load in loads:
            slowdowns = []
            for (l, rep), trace in traces.items():
                if l != load:
                    continue
                path = raw_dir / f"load{load_label(load)}_rep{rep}_{system}.out"
                if path.exists():
                    slowdowns += [r[-1] for r in job_slowdowns(path, parse_trace_jobs(trace))]
            row.append(percentile(slowdowns, 99) if slowdowns else None)
        p99[system] = row
    return {"loads": list(loads), "p99": p99}
