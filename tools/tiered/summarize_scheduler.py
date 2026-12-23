#!/usr/bin/env python3
"""Aggregate the llm_benchmark JSON files of tools/tiered/run_scheduler.sh.

  summarize_scheduler.py experiments/tiered/scheduler/qwen3 [--csv out.csv]

Per variant and allocator: mean over seeds and the five held-out streams of the SLO cost,
energy per request, deadline-miss rate and p95 latency (and the standard deviation over seeds).
"""
import argparse
import csv
import glob
import json
import os
import statistics as st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--csv")
    args = ap.parse_args()
    table = {}
    for path in sorted(glob.glob(os.path.join(args.root, "*", "seed*", "*.json"))):
        variant = path.split(os.sep)[-3]
        r = json.load(open(path))
        per_alloc = {}
        for stream in r["evaluation_streams"]:
            for m in stream["metrics"]:
                per_alloc.setdefault(m["allocator"], []).append(m)
        for alloc, ms in per_alloc.items():
            row = {k: st.mean(m[k] for m in ms) for k in
                   ("slo_cost_per_request_mwh", "energy_per_request_mwh", "deadline_miss_rate", "p95_latency")}
            table.setdefault((variant, alloc), []).append(row)
    rows = []
    for (variant, alloc), seeds in sorted(table.items()):
        row = {"variant": variant, "allocator": alloc, "seeds": len(seeds)}
        for k in ("slo_cost_per_request_mwh", "energy_per_request_mwh", "deadline_miss_rate", "p95_latency"):
            vals = [s[k] for s in seeds]
            row[k] = st.mean(vals)
            row[k + "_sd"] = st.pstdev(vals) if len(vals) > 1 else 0.0
        rows.append(row)
    print(f"{'variant':12} {'allocator':22} {'n':>2} {'SLO cost mWh/req':>18} {'energy mWh/req':>15} {'miss %':>8} {'p95 s':>7}")
    for r in sorted(rows, key=lambda r: (r["variant"], r["slo_cost_per_request_mwh"])):
        print(f"{r['variant']:12} {r['allocator']:22} {r['seeds']:>2} "
              f"{r['slo_cost_per_request_mwh']:>10.2f} ±{r['slo_cost_per_request_mwh_sd']:<6.2f} "
              f"{r['energy_per_request_mwh']:>15.2f} {100 * r['deadline_miss_rate']:>8.2f} {r['p95_latency']:>7.2f}")
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
