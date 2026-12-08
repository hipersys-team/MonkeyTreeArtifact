#!/usr/bin/env python3
"""
Parse Figure 6's MonkeyTree logs into the Figure 12 (migration duration CDF) data.

A job's migration lasts from its `StartJobMigrationFlows job=J` line to the
matching `CompleteJobMigration job=J` line (a job's starts and completions are
paired in order), plus the post-migration restart delay that golden_spine logs
on its `SchedulePostMigrationRestart ... delay=<us>us` lines (10 s by default,
the re-initialization pause measured on the testbed). This is the computation
behind the paper's Figure 12.

Figure 12 uses the monkeytree_perfect runs of rep 1 of the Figure 6 experiment
(run_load_vs_slowdown.py) at loads 0.7-1.0.

Output: a JSON file in the format plots/fig12_migration_duration_cdf.py reads.

Usage:
    python3 scripts/experiments/run_load_vs_slowdown.py --loads 0.7 0.8 0.9 1.0 --systems monkeytree_perfect
    python3 scripts/experiments/extract_migration_durations.py \\
        --raw-dir results/load_vs_slowdown/raw \\
        --out results/load_vs_slowdown/fig12_migration_duration_data.json
    python3 plots/fig12_migration_duration_cdf.py --data results/load_vs_slowdown/fig12_migration_duration_data.json
"""

import argparse
import json
import re
from pathlib import Path

from common import REPO_ROOT, load_label

START_RE = re.compile(r"^(\d+)\s+StartJobMigrationFlows\s+job=(\d+)")
COMPLETE_RE = re.compile(r"^(\d+)\s+CompleteJobMigration\s+job=(\d+)")
DELAY_RE = re.compile(r"SchedulePostMigrationRestart.*delay=(\d+)us")


def migration_durations_s(out_path: Path):
    """Per-migration durations in seconds, including the post-migration delay."""
    post_delay_us = 0
    with open(out_path, errors="replace") as f:
        for line in f:
            m = DELAY_RE.search(line)
            if m:
                post_delay_us = int(m.group(1))
                break
    starts = {}
    durations = []
    with open(out_path, errors="replace") as f:
        for line in f:
            m = START_RE.match(line)
            if m:
                starts.setdefault(int(m.group(2)), []).append(int(m.group(1)))
                continue
            m = COMPLETE_RE.match(line)
            if m:
                pending = starts.get(int(m.group(2)), [])
                if pending:
                    durations.append((int(m.group(1)) - pending.pop(0) + post_delay_us) / 1e6)
    return durations


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "results" / "load_vs_slowdown" / "raw")
    parser.add_argument("--out", type=Path, default=None,
                        help="Default: fig12_migration_duration_data.json next to --raw-dir")
    parser.add_argument("--loads", type=float, nargs="+", default=[0.7, 0.8, 0.9, 1.0])
    parser.add_argument("--system", default="monkeytree_perfect")
    parser.add_argument("--rep", type=int, default=1)
    args = parser.parse_args()
    out = args.out or args.raw_dir.parent / "fig12_migration_duration_data.json"

    durations = {}
    for load in args.loads:
        path = args.raw_dir / f"load{load_label(load)}_rep{args.rep}_{args.system}.out"
        if not path.exists():
            print(f"  missing {path}; skipped")
            continue
        durations[str(load)] = migration_durations_s(path)
        print(f"  load {load}: {len(durations[str(load)])} migrations")

    data = {"loads": args.loads, "system": args.system, "rep": args.rep, "durations_with_delay": durations}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
