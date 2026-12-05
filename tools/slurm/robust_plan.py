#!/usr/bin/env python3
"""Plan the robust-training sweep and split it over the hosts.

Two variants per setting, both evaluated on the nominal load and on the
perturbed loads of generalisation_plan.PERTURB (in EXTRA_ARGS):
  nominal : trained on the nominal load (as the generalisation runs), now with
            the heuristics' validation rewards for the safe fallback;
  robust  : trained, checkpoint-selected and switch-searched under varied load
            (--train-perturb TRAIN, values different from the test ones).
Settings: fixed model and joint routing, ramp, spikes, diurnal and two-level
load; seeds 42-56 on 5 GPUs, 42-51 on 20 GPUs, 42-46 on 40 GPUs (fixed model).
Tasks are placed longest first on the slot where they finish earliest.

Usage: robust_plan.py OUTDIR
Writes OUTDIR/<host>-nominal.txt and <host>-robust.txt (longest first); the
variant is set at submission (submit_robust.sh: --train-perturb TRAIN in
EXTRA_ARGS and its own result directory), so task lines stay short.
"""
import heapq
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from generalisation_plan import SHAPES, JOINT  # noqa: E402

TRAIN = "level:1,shift:-7,shift:-3,shift:3,shift:7,level:0.9,level:1.1,peak:1.1"
SEEDS = {1: range(42, 57), 4: range(42, 52), 8: range(42, 47)}
# Measured minutes (ethnode) of the generalisation runs per (K, routing, shape);
# 40-GPU fixed-model values extrapolated (about 3.5x the 20-GPU ones).
MINUTES = {
    (1, "fixed", "ramp"): 1.7, (1, "fixed", "diurnal"): 0.2, (1, "fixed", "twolevel"): 0.6,
    (1, "fixed", "spikes"): 2.2, (1, "joint", "ramp"): 11.8, (1, "joint", "diurnal"): 1.1,
    (1, "joint", "twolevel"): 11.6, (1, "joint", "spikes"): 3.9,
    (4, "fixed", "ramp"): 31.9, (4, "fixed", "diurnal"): 4.0, (4, "fixed", "twolevel"): 19.2,
    (4, "fixed", "spikes"): 23.0, (4, "joint", "ramp"): 188.8, (4, "joint", "diurnal"): 14.4,
    (4, "joint", "twolevel"): 105.9, (4, "joint", "spikes"): 58.0,
    (8, "fixed", "ramp"): 110.0, (8, "fixed", "diurnal"): 15.0, (8, "fixed", "twolevel"): 65.0,
    (8, "fixed", "spikes"): 80.0,
}
ROBUST_COST = 1.15  # heuristic validation and varied (partly higher) training load
HOSTS = {"ethnode": (8, 1.0, 6 * 60 * 0.8), "ie350": (4, 0.93, 12 * 60 * 0.8), "alijagepe": (4, 0.70, 1e9)}


def line(seed, shape, k, routing):
    schedule, n = SHAPES[shape]
    scale = f" --fleet-scale {k}" if k > 1 else ""
    extra = JOINT if routing == "joint" else ""
    return f"55 {seed}{scale} --rate-schedule {schedule} --n-prompts {n}{extra} --learners meta,switch"


def main():
    out = sys.argv[1]
    tasks = []
    for (k, routing, shape), minutes in MINUTES.items():
        for seed in SEEDS[k]:
            for variant in ("nominal", "robust"):
                cost = minutes * (ROBUST_COST if variant == "robust" else 1.1)
                tasks.append((cost, variant, line(seed, shape, k, routing)))
    tasks.sort(reverse=True)
    slots = [(0.0, h, i) for h, (n, _, _) in HOSTS.items() for i in range(n)]
    plan = {h: [] for h in HOSTS}
    for cost, variant, task in tasks:
        best = None
        for finish, h, i in slots:
            minutes = cost / HOSTS[h][1]
            if minutes > HOSTS[h][2]:
                continue
            if best is None or finish + minutes < best[0]:
                best = (finish + minutes, h, i, minutes)
        end, h, i, minutes = best
        slots = [(end if (hh, j) == (h, i) else f, hh, j) for f, hh, j in slots]
        plan[h].append((minutes, variant, task))
    os.makedirs(out, exist_ok=True)
    for h, items in plan.items():
        items.sort(reverse=True)
        finish = max(f for f, hh, _ in slots if hh == h)
        print(f"{h:10s} {len(items):4d} tasks, {sum(m for m, *_ in items) / 60:6.1f} h of work, "
              f"done after about {finish / 60:4.1f} h")
        for variant in ("nominal", "robust"):
            with open(os.path.join(out, f"{h}-{variant}.txt"), "w") as f:
                f.write("".join(t + "\n" for _, v, t in items if v == variant))


if __name__ == "__main__":
    main()
