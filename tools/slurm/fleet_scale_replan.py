#!/usr/bin/env python3
"""Replan the pending tasks of the fleet-scale sweep with measured runtimes.

The first plan (fleet_scale_plan.py) estimated every task from shortened
calibration runs. The first 8x tasks showed that the DQN takes 0.3-0.7 of
its planned time and the meta-controller training about 1.5 times as much.
This script corrects every pending task component by component and places
the tasks again (longest first, on the slot where they finish earliest),
starting from the time the running tasks still need.

Usage: tools/slurm/fleet_scale_replan.py PLANDIR PENDING_LIST
PENDING_LIST has one line per pending task: "<host> <index>", the index in
PLANDIR/<host>.txt (moved tasks are listed under their original host).
Writes PLANDIR/replan-<host>.txt and prints the expected finish per host.
"""
import heapq
import re
import sys

SHARE = {"dqn": 0.54, "meta": 0.20, "switch": 0.22}
EVAL = 0.04
# Measured DQN factors of 8x tasks (actual / planned); other 8x tasks 0.45.
DQN8 = {("fixed", "ramp"): 0.28, ("joint", "ramp"): 0.28, ("joint", "twolevel"): 0.36,
        ("joint", "spikes"): 0.69}
SCEN = {  # name: (DQN factor by K for K < 8, meta/switch factor by K)
    "optimistic": ({4: 0.5, 2: 0.7}, {8: 1.3, 4: 1.1, 2: 1.0}),
    "central": ({4: 0.65, 2: 0.85}, {8: 1.5, 4: 1.25, 2: 1.1}),
    "pessimistic": ({4: 0.85, 2: 1.0}, {8: 1.8, 4: 1.5, 2: 1.25}),
}
HOSTS = {"ethnode": (8, 1.0, 6 * 60), "ie350": (4, 0.93, 12 * 60), "alijagepe": (4, 0.70, float("inf"))}
# Hours the running tasks still need, one entry per slot.
RUNNING = {"ethnode": [2.0] * 5 + [0.1, 0.1, 4.1], "ie350": [0.9] * 4, "alijagepe": [1.6, 0.9, 1.4, 1.8]}
SHAPES = {"10:15": "ramp", "20:55": "spikes", "10:20": "diurnal", "15:60": "twolevel", "5:40": "low"}


def parse(line):
    k = int(re.search(r"fleet-scale (\d+)", line).group(1))
    shape = SHAPES[re.search(r"schedule (\d+:\d+)", line).group(1)]
    routing = "joint" if "joint_routing" in line else "fixed"
    m = re.search(r"learners (\S+)", line)
    return k, shape, routing, (m.group(1).split(",") if m else list(SHARE))


def corrected(line, minutes, scen):
    dqn_k, meta_k = SCEN[scen]
    k, shape, routing, parts = parse(line)
    planned_share = sum(SHARE[p] for p in parts) + EVAL
    f_dqn = DQN8.get((routing, shape), 0.45) if k == 8 else dqn_k[k]
    f_meta = meta_k[k]
    return minutes / planned_share * (sum(SHARE[p] * (f_dqn if p == "dqn" else f_meta) for p in parts) + EVAL)


def main():
    plandir, pending_path = sys.argv[1], sys.argv[2]
    lines = {h: open(f"{plandir}/{h}.txt").read().splitlines() for h in HOSTS}
    mins = {h: [float(x) for x in open(f"{plandir}/{h}.minutes")] for h in HOSTS}
    tasks = []
    for row in open(pending_path):
        host, idx = row.split()
        line, m = lines[host][int(idx)], mins[host][int(idx)]
        tasks.append((corrected(line, m, "central"), corrected(line, m, "pessimistic"), line))
    tasks.sort(reverse=True)
    slots = [(h * 60, host, i) for host, hours in RUNNING.items() for i, h in enumerate(hours)]
    plan = {h: [] for h in HOSTS}
    for central, pessimistic, line in tasks:
        best = None
        for finish, host, i in slots:
            _, speed, limit = HOSTS[host]
            if pessimistic / speed > 0.9 * limit:
                continue
            end = finish + central / speed
            if best is None or end < best[0]:
                best = (end, host, i)
        end, host, i = best
        slots = [(end if (h, j) == (host, i) else f, h, j) for f, h, j in slots]
        plan[host].append((central / HOSTS[host][1], line))
    for host, items in plan.items():
        finish = max(f for f, h, _ in slots if h == host)
        print(f"{host:10s} {len(items):3d} pending tasks, done after about {finish / 60:4.1f} h (central estimate)")
        items.sort(reverse=True)
        with open(f"{plandir}/replan-{host}.txt", "w") as f:
            f.write("".join(line + "\n" for _, line in items))


if __name__ == "__main__":
    main()
