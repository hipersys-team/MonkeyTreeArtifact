#!/usr/bin/env python3
"""
Parse golden_spine logs into the Figure 7 (fragmentation over time) data.

golden_spine prints the whole cluster's placement after every job is
scheduled, every job completes and every migration round finishes. For each of
those placements this computes, ring-weighted:

  per ToR      the sum of ring_count over every *fragmented* segment (a job,
               or one pipeline stage of a pipeline job, whose workers span
               more than one ToR) that has workers on that ToR
  total_rings  the sum of the per-ToR values ("Total DP-Flows (cross-ToR)")
  max_rings_per_tor  the largest per-ToR value ("Max DP-flows per ToR")

One data point per logged placement, in log order (event_indices), with its
simulation time in hours (time_hours). This is the computation behind the
paper's Figure 7.

Output: a JSON file in the format plots/fig07_fragmentation.py reads.

Usage:
    python3 scripts/experiments/extract_fragmentation_data.py \\
        --raw-dir results/fragmentation/raw --trace-dir results/fragmentation/traces \\
        --out results/fragmentation/fig07_fragmentation_data.json
"""

import argparse
import json
import re
from pathlib import Path

from common import load_label, parse_trace_jobs

SYSTEMS = ["ecmp", "crux", "monkeytree_perfect"]
SYSTEM_NAMES = {"ecmp": "ECMP", "crux": "Crux", "monkeytree_perfect": "MTree"}
SYSTEM_COLORS = {"ecmp": "#1f77b4", "crux": "#ff7f0e", "monkeytree_perfect": "#d62728"}

# Ring counts by job type, from the job's parallelization strategy:
#   DP / FSDP: 1 ring (a single AllReduce)
#   TP+DP (strided ring, stride 8): 8 independent rings
#   pipeline jobs: (num_stages, rings_per_stage); each stage is its own segment
JOB_RING_COUNTS = {
    "llama2_70b_fsdp": 1,
    "llama3_70b_fsdp": 1,
    "gpt_7b_dp": 1,
    "gpt_13b_dp": 1,
    "gpt_oss_20b_dp_moe": 1,
    "gpt_oss_120b_dp_moe": 1,
    "llama2_70b_tp_dp": 8,
    "llama3_70b_tp_dp": 8,
    "gpt_pp_dp": (4, 1),
    "llama2_70b_tp_dp_pp_2": (2, 8),
    "llama2_70b_tp_dp_pp_4": (4, 8),
    "megatron_3d": (4, 8),
    "s1": 1,
    "s2": 1,
    "s3": 1,
    "canon": 1,
}

TOPOLOGY_RE = re.compile(r"^Topology (\d+) (\d+) (\d+)")
PLACEMENT_RE = re.compile(r"^(\d+) Placement$")
HOST_RE = re.compile(r"^\s+host (\d+) -> (?:job (\d+)|-)$")


def read_placements(out_path: Path):
    """Yield (time_us, {job_id: [hosts]}) for each Placement block, in log order."""
    current = None
    with open(out_path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if current is not None:
                m = HOST_RE.match(line)
                if m:
                    if m.group(2) is not None:
                        current[1].setdefault(int(m.group(2)), []).append(int(m.group(1)))
                    continue
                yield current
                current = None
            m = PLACEMENT_RE.match(line)
            if m:
                current = (int(m.group(1)), {})
    if current is not None:
        yield current


def read_topology(out_path: Path):
    """(hosts_per_tor, num_tors) from the 'Topology <hosts_per_leaf> <num_leaves> <num_spines>' line."""
    with open(out_path, errors="replace") as f:
        for line in f:
            m = TOPOLOGY_RE.match(line)
            if m:
                return int(m.group(1)), int(m.group(2))
    raise SystemExit(f"No Topology line in {out_path}")


def tor_traffic_over_time(out_path: Path, trace_path: Path):
    trace_jobs = parse_trace_jobs(trace_path)
    hosts_per_tor, num_tors = read_topology(out_path)
    series = {"event_indices": [], "time_hours": [], "total_rings": [], "max_rings_per_tor": []}
    for event_idx, (time_us, job_to_hosts) in enumerate(read_placements(out_path)):
        tor_rings = [0] * num_tors
        for job_id, hosts in job_to_hosts.items():
            if job_id not in trace_jobs:
                continue
            job_type, num_workers, _ = trace_jobs[job_id]
            ring_info = JOB_RING_COUNTS.get(job_type, 1)
            if isinstance(ring_info, tuple):
                # Pipeline job: each stage is a separate segment, workers in host order.
                num_stages, rings_per_stage = ring_info
                per_stage = num_workers // num_stages
                host_list = sorted(hosts)
                segments = [(host_list[s * per_stage:min((s + 1) * per_stage, len(host_list))], rings_per_stage)
                            for s in range(num_stages) if s * per_stage < len(host_list)]
            else:
                segments = [(hosts, ring_info)]
            for seg_hosts, rings in segments:
                tors = {h // hosts_per_tor for h in seg_hosts}
                if len(tors) > 1:  # fragmented: spans more than one ToR
                    for tor in tors:
                        if tor < num_tors:
                            tor_rings[tor] += rings
        series["event_indices"].append(event_idx)
        series["time_hours"].append(time_us / 3.6e9)
        series["total_rings"].append(sum(tor_rings))
        series["max_rings_per_tor"].append(max(tor_rings) if tor_rings else 0)
    return series


def extract(raw_dir: Path, trace_dir: Path, loads, systems, rep: int):
    time_series = {}
    for load in loads:
        trace_path = trace_dir / f"load{load_label(load)}_rep{rep}.trace"
        for system in systems:
            out_path = raw_dir / f"load{load_label(load)}_rep{rep}_{system}.out"
            if not out_path.exists() or not trace_path.exists():
                print(f"  missing {out_path.name}; skipped")
                continue
            time_series.setdefault(str(load), {})[system] = tor_traffic_over_time(out_path, trace_path)
    return {
        "loads": list(loads),
        "systems": list(systems),
        "system_names": {s: SYSTEM_NAMES.get(s, s) for s in systems},
        "system_colors": {s: SYSTEM_COLORS.get(s, "#95a5a6") for s in systems},
        "time_series": time_series,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory of load{XX}_rep{N}_{system}.out logs")
    parser.add_argument("--trace-dir", type=Path, required=True, help="Directory of load{XX}_rep{N}.trace files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--loads", type=float, nargs="+", default=[0.7, 0.8, 0.9, 1.0])
    parser.add_argument("--systems", nargs="+", default=SYSTEMS)
    parser.add_argument("--rep", type=int, default=1)
    args = parser.parse_args()
    data = extract(args.raw_dir, args.trace_dir, args.loads, args.systems, args.rep)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
