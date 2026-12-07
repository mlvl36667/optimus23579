#!/usr/bin/env python3
"""Data-centre energy from the simulated GPU energy (post-processing only).

The simulator's energy per request is GPU energy: active, idle, sleep and
wake-up. A data centre also pays for the host of every GPU (CPU, memory,
network; here a constant HOST watts per GPU, on for the whole run, also while
the GPU sleeps) and for cooling and power delivery (the power usage
effectiveness PUE multiplies all IT energy). Deadline and quality penalties do
not change, so

    E_dc = PUE * (E_gpu + HOST * n_gpus * T / n_requests)
    J_dc = J - E_gpu + E_dc

per request, with T the arrival span of the stream (requests / mean rate of
the schedule). Results are means over the evaluation streams, then over seeds,
as in the paper's figures.

Usage: datacenter_energy.py [--csv OUT] DIR [DIR ...]
DIR are result directories (one setting, one JSON per seed).
"""
import csv
import functools
import glob
import json
import statistics as st
import sys

PUE = [1.0, 1.2, 1.5]
HOST_W = [0.0, 50.0, 100.0]
LEARNERS = ("dqn", "meta", "switch_oracle", "mpc")


def mean_rate(schedule):
    return sum(p["rate"] * p["seconds"] for p in schedule) / sum(p["seconds"] for p in schedule)


@functools.lru_cache(maxsize=None)
def load(path):
    return json.load(open(path))


def seed_costs(path, pue, host):
    """allocator -> data-centre cost per request (mWh), mean over streams."""
    d = load(path)
    rate = mean_rate(d["rate_schedule"])
    acc = {}
    for s in d["evaluation_streams"]:
        for m in s["metrics"]:
            span = m["n_jobs"] / rate
            host_mwh = host * m["n_gpus"] * span / 3.6 / m["n_jobs"]
            e_dc = pue * (m["energy_per_request_mwh"] + host_mwh)
            j = m["slo_cost_per_request_mwh"] - m["energy_per_request_mwh"] + e_dc
            acc.setdefault(m["allocator"], []).append(j)
    return {a: st.mean(v) for a, v in acc.items()}


def main():
    args = sys.argv[1:]
    out = None
    if args[:1] == ["--csv"]:
        out, args = args[1], args[2:]
    rows = []
    for d in args:
        files = sorted(glob.glob(f"{d}/*seed*.json"))
        if not files:
            continue
        for pue in PUE:
            for host in HOST_W:
                per_seed = [seed_costs(f, pue, host) for f in files]
                allocs = per_seed[0].keys()
                mean = {a: st.mean(s[a] for s in per_seed if a in s) for a in allocs}
                heur = {a: v for a, v in mean.items() if a not in LEARNERS}
                best = min(heur, key=heur.get)
                row = {"dir": d, "pue": pue, "host_w": host, "best": best, "best_j": round(heur[best], 4)}
                for a in LEARNERS:
                    if a in mean:
                        row[f"{a}_rel"] = round(100 * (mean[a] / heur[best] - 1), 2)
                rows.append(row)
                print(f"{d[-60:]:60s} PUE {pue:.1f} host {host:5.0f} W  best {best:20s} "
                      f"J {heur[best]:6.3f}  " + "  ".join(f"{a[:6]} {row[a + '_rel']:+6.1f}%"
                                                         for a in LEARNERS if a + "_rel" in row))
    if out:
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
