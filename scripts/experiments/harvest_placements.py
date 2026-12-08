#!/usr/bin/env python3
"""
Harvest Figure 16's starting placements from Figure 6 runs.

Section 6.9 of the paper starts the EP-dominated runs from "sampled placements
of normal runs: MonkeyTree placements for MonkeyTree variants, and ECMP
placements for all other systems". This script makes those placements:

  1. Take a 1024-GPU Figure 6 run (run_load_vs_slowdown.py) of the source
     system (ecmp or monkeytree_perfect) and pick the placement golden_spine
     logged in the middle of the run (the middle `Placement` block by count:
     high occupancy, and for ECMP high fragmentation).
  2. Remap every job in it onto the seq16k job types, which only come in 16-
     and 32-GPU sizes, working on whole 8-GPU servers (blocks):
        16 GPUs -> one 16-GPU job          32 GPUs -> one 32-GPU job
        48 GPUs -> one 32 + one 16         64 GPUs -> two 32s
        24 GPUs -> one 16 + a leftover block
        other   -> peel off 32s, then 16s; leftover blocks to a pool
     Split jobs are dealt out ToR by ToR so each piece spans as many ToRs as
     possible (keeping the fragmentation). Pooled leftover blocks are
     recombined into 16-GPU jobs the same way; any last odd block is left free.
     Each new job's type is drawn uniformly among the seq16k types of its size.
  3. Give every job a random iteration count in [10, 500] and write an
     initial-state snapshot golden_spine can start from.

Randomness is seeded per rep (seed + rep), so the output is reproducible.

Usage:
    python3 scripts/experiments/harvest_placements.py --system ecmp \\
        --raw-dir results/load_vs_slowdown/raw --out-dir results/ep_dominated/initial_states/ecmp
"""

import argparse
import random
import re
from collections import defaultdict
from pathlib import Path

GPUS_PER_TOR = 64
NUM_TORS = 16
BLOCK = 8  # GPUs per server; jobs are placed on whole blocks
BLOCKS_PER_TOR = GPUS_PER_TOR // BLOCK

SIZE16_TYPES = ["seq16k/gpt_20b_16gpu", "seq16k/qwen3_a3b_16gpu"]
SIZE32_TYPES = ["seq16k/gpt_120b_32gpu", "seq16k/gpt_20b_32gpu", "seq16k/qwen3_a3b_32gpu"]

HOST_RE = re.compile(r"\s+host (\d+) -> (job (\d+)|-)")


def tor_of(host):
    return host // GPUS_PER_TOR


def tor_of_block(block):
    return block // BLOCKS_PER_TOR


def blocks_to_hosts(blocks):
    hosts = []
    for b in blocks:
        hosts.extend(range(b * BLOCK, b * BLOCK + BLOCK))
    return sorted(hosts)


def middle_placement(out_path: Path):
    """host -> job_id of the middle `Placement` block of a golden_spine log."""
    offsets = []
    with open(out_path, errors="replace") as f:
        for i, line in enumerate(f):
            if line.rstrip().endswith(" Placement"):
                offsets.append(i)
    if not offsets:
        raise SystemExit(f"No Placement blocks in {out_path}")
    start = offsets[len(offsets) // 2]
    host_to_job = {}
    with open(out_path, errors="replace") as f:
        for i, line in enumerate(f):
            if i <= start:
                continue
            m = HOST_RE.match(line)
            if m:
                if m.group(3) is not None:
                    host_to_job[int(m.group(1))] = int(m.group(3))
                continue
            if line.startswith("  job ") or line.startswith("    worker "):
                continue
            if not line.startswith(" "):
                break
    return host_to_job


def split_blocks_maximize_frag(blocks, block_sizes):
    """Partition `blocks` into groups of the given block counts, dealing blocks
    round-robin ToR by ToR so every group spans as many ToRs as possible."""
    assert sum(block_sizes) <= len(blocks), f"need {sum(block_sizes)} blocks, have {len(blocks)}"
    by_tor = defaultdict(list)
    for b in blocks:
        by_tor[tor_of_block(b)].append(b)
    groups = [[] for _ in block_sizes]
    remaining = list(block_sizes)
    gi = 0
    for tor in sorted(by_tor):
        for b in sorted(by_tor[tor]):
            if all(r == 0 for r in remaining):
                break
            for _ in range(len(groups)):
                if remaining[gi] > 0:
                    groups[gi].append(b)
                    remaining[gi] -= 1
                    gi = (gi + 1) % len(groups)
                    break
                gi = (gi + 1) % len(groups)
    return groups


def remap(host_to_job, rng):
    """[(job_type, hosts)] of seq16k jobs covering the harvested placement, and
    the number of GPUs left free."""
    job_blocks = defaultdict(set)
    for h, j in host_to_job.items():
        job_blocks[j].add(h // BLOCK)

    new_jobs, leftover = [], []
    for j in sorted(job_blocks):
        blocks = sorted(job_blocks[j])
        nb = len(blocks)
        if nb == 2:
            new_jobs.append((rng.choice(SIZE16_TYPES), blocks_to_hosts(blocks)))
        elif nb == 4:
            new_jobs.append((rng.choice(SIZE32_TYPES), blocks_to_hosts(blocks)))
        elif nb == 6:
            g32, g16 = split_blocks_maximize_frag(blocks, [4, 2])
            new_jobs.append((rng.choice(SIZE32_TYPES), blocks_to_hosts(g32)))
            new_jobs.append((rng.choice(SIZE16_TYPES), blocks_to_hosts(g16)))
        elif nb == 8:
            g1, g2 = split_blocks_maximize_frag(blocks, [4, 4])
            new_jobs.append((rng.choice(SIZE32_TYPES), blocks_to_hosts(g1)))
            new_jobs.append((rng.choice(SIZE32_TYPES), blocks_to_hosts(g2)))
        elif nb == 3:
            g16, g8 = split_blocks_maximize_frag(blocks, [2, 1])
            new_jobs.append((rng.choice(SIZE16_TYPES), blocks_to_hosts(g16)))
            leftover.extend(g8)
        else:
            rem = blocks
            while len(rem) >= 4:
                g32, rem = split_blocks_maximize_frag(rem, [4, len(rem) - 4])
                new_jobs.append((rng.choice(SIZE32_TYPES), blocks_to_hosts(g32)))
            while len(rem) >= 2:
                g16, rem = split_blocks_maximize_frag(rem, [2, len(rem) - 2])
                new_jobs.append((rng.choice(SIZE16_TYPES), blocks_to_hosts(g16)))
            leftover.extend(rem)

    n16 = len(leftover) // 2
    if n16 > 0:
        for g in split_blocks_maximize_frag(leftover, [2] * n16):
            new_jobs.append((rng.choice(SIZE16_TYPES), blocks_to_hosts(g)))
    freed = (len(leftover) - n16 * 2) * BLOCK
    return new_jobs, freed


def frag_stats(new_jobs):
    """(occupied GPUs, per-ToR count of multi-ToR jobs, #multi-ToR jobs, #jobs)."""
    tor_jobs = [set() for _ in range(NUM_TORS)]
    job_tors = {}
    for idx, (_t, hosts) in enumerate(new_jobs):
        for h in hosts:
            tor_jobs[tor_of(h)].add(idx)
            job_tors.setdefault(idx, set()).add(tor_of(h))
    frag_ids = {i for i, ts in job_tors.items() if len(ts) > 1}
    per_tor = [sum(1 for i in tor_jobs[t] if i in frag_ids) for t in range(NUM_TORS)]
    return sum(len(h) for _t, h in new_jobs), per_tor, len(frag_ids), len(new_jobs)


def write_snapshot(path: Path, new_jobs, rng, min_iters, max_iters):
    lines = [str(len(new_jobs))]
    for jid, (jtype, hosts) in enumerate(new_jobs):
        lines.append(f"{jid}: {len(hosts)} {jtype} {rng.randint(min_iters, max_iters)}")
    lines += ["", "Placement"]
    for h, jid in sorted((h, jid) for jid, (_t, hosts) in enumerate(new_jobs) for h in hosts):
        lines.append(f"{h}: {jid}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def harvest(raw_dir: Path, system: str, load_label: str, reps, out_dir: Path,
            seed: int = 20260626, min_iters: int = 10, max_iters: int = 500):
    """Write out_dir/load{label}_rep{N}.snapshot for each rep; return their paths."""
    print(f"Harvesting {system} placements from {raw_dir}")
    print(f"{'rep':<5}{'occ':>10}{'jobs':>7}{'frag_jobs':>11}{'avg/ToR':>9}{'max/ToR':>9}{'freed':>7}")
    written = {}
    for rep in reps:
        src = raw_dir / f"load{load_label}_rep{rep}_{system}.out"
        if not src.exists():
            print(f"rep{rep}: MISSING {src}")
            continue
        rng = random.Random(seed + rep)
        new_jobs, freed = remap(middle_placement(src), rng)
        occ, per_tor, nfrag, njobs = frag_stats(new_jobs)
        out = out_dir / f"load{load_label}_rep{rep}.snapshot"
        write_snapshot(out, new_jobs, rng, min_iters, max_iters)
        written[rep] = out
        print(f"{rep:<5}{occ:>7}/1024{njobs:>7}{nfrag:>11}{sum(per_tor) / NUM_TORS:>9.2f}{max(per_tor):>9}{freed:>7}")
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True, help="Figure 6 raw/ directory")
    ap.add_argument("--system", default="ecmp", help="Source system: ecmp or monkeytree_perfect")
    ap.add_argument("--load-label", default="10", help="Source load (default 10 = 100%%)")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20260626)
    args = ap.parse_args()
    harvest(args.raw_dir, args.system, args.load_label, range(1, args.reps + 1), args.out_dir, args.seed)


if __name__ == "__main__":
    main()
