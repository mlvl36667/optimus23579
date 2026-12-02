#!/usr/bin/env python3
"""Summarise a SLURM load sweep (tools/slurm/submit_load_sweep.sh output).

Usage: python3 tools/analysis/summarize_sweep.py OUTDIR [--csv FILE]

OUTDIR holds r<RATE>[_<variant>]/<config>_masked_seed<S>.json files. For each
(rate, variant) the heuristics come from one file (they do not depend on the
DQN training seed); the DQN is averaged over all training seeds and also
reported as the min/max of the per-seed means. Every number is averaged over
the evaluation streams of a file.

Columns: energy in mWh/request (1 mWh = 3.6 J), mean answer quality, share of
answers below the quality floor (%), mean and p95 latency (s), deadline
misses (%), and the share of requests each model served (joint routing).
"""
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict

FIELDS = ["rate", "variant", "allocator", "seeds", "energy_mwh", "energy_mwh_min", "energy_mwh_max",
          "quality", "quality_below_floor_pct", "mean_latency_s", "p95_latency_s", "deadline_miss_pct",
          "share_small", "share_medium", "share_large"]


def stream_means(data, allocator):
    """Per-file means of one allocator over its evaluation streams."""
    rows = [m for st in data["evaluation_streams"] for m in st["metrics"] if m["allocator"] == allocator]
    if not rows:
        return None
    mean = lambda key: sum(r.get(key) or 0.0 for r in rows) / len(rows)
    share = defaultdict(float)
    for r in rows:
        for model, value in (r.get("model_share") or {}).items():
            share[model] += value / len(rows)
    return {
        "energy_mwh": mean("energy_per_request_j") / 3.6,
        "quality": mean("mean_quality"),
        "quality_below_floor_pct": 100 * mean("quality_violation_rate"),
        "mean_latency_s": mean("mean_latency"),
        "p95_latency_s": mean("p95_latency"),
        "deadline_miss_pct": 100 * mean("deadline_miss_rate"),
        "share_small": share.get("SmallLM", 0.0),
        "share_medium": share.get("MediumLM", 0.0),
        "share_large": share.get("LargeLM", 0.0),
    }


def summarise(outdir):
    rows = []
    groups = defaultdict(list)
    for path in glob.glob(os.path.join(outdir, "r*", "*.json")):
        m = re.match(r"r([0-9.]+)(?:_(.*))?$", os.path.basename(os.path.dirname(path)))
        if m:
            groups[(float(m.group(1)), m.group(2) or "")].append(path)
    for (rate, variant), paths in sorted(groups.items()):
        files = sorted((json.load(open(p)) for p in paths), key=lambda d: d["seed"])
        allocators = [m["allocator"] for m in files[0]["evaluation_streams"][0]["metrics"]]
        for allocator in sorted(allocators, key=lambda a: (a == "dqn", a)):
            per_file = [stream_means(d, allocator) for d in (files if allocator == "dqn" else files[:1])]
            per_file = [p for p in per_file if p]
            row = {"rate": rate, "variant": variant, "allocator": allocator, "seeds": len(per_file)}
            for key in per_file[0]:
                row[key] = sum(p[key] for p in per_file) / len(per_file)
            row["energy_mwh_min"] = min(p["energy_mwh"] for p in per_file)
            row["energy_mwh_max"] = max(p["energy_mwh"] for p in per_file)
            rows.append(row)
    return rows


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = summarise(sys.argv[1])
    if not rows:
        sys.exit(f"no results under {sys.argv[1]}/r*/")
    joint = any(r["share_small"] + r["share_medium"] + r["share_large"] > 0 for r in rows)
    head = f"{'λ':>7} {'változat':28} {'stratégia':20} {'mWh/kérés':>17} {'minőség':>7} {'<q̲ %':>6} " \
           f"{'átl. s':>6} {'p95 s':>6} {'túll. %':>7}" + ("  modellarány K/K/N" if joint else "")
    print(head)
    for r in rows:
        spread = f"({r['energy_mwh_min']:.2f}–{r['energy_mwh_max']:.2f})" if r["seeds"] > 1 else ""
        line = (f"{r['rate']:>7g} {r['variant'][:28]:28} {r['allocator']:20} {r['energy_mwh']:6.2f} {spread:>10} "
                f"{r['quality']:7.3f} {r['quality_below_floor_pct']:6.1f} {r['mean_latency_s']:6.2f} "
                f"{r['p95_latency_s']:6.2f} {r['deadline_miss_pct']:7.2f}")
        if joint:
            line += f"  {r['share_small']:.2f}/{r['share_medium']:.2f}/{r['share_large']:.2f}"
        print(line)
    if "--csv" in sys.argv:
        with open(sys.argv[sys.argv.index("--csv") + 1], "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
