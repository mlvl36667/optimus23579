#!/usr/bin/env python3
"""Plan the fleet-scale sweep and split it over the SLURM hosts.

Every task trains and evaluates one (routing, load shape, fleet scale K, seed)
with the flags of the unified eight-sample runs plus --fleet-scale K. Task cost
is estimated as

    base(routing, shape) * calib(routing, shape, K) / calib(routing, shape, 1),

where base is the measured runtime of the K = 1 run (minutes on ethnode) and
calib the runtime of a shortened run on ethnode (calibration.csv, written by
the calibration in tools/slurm/README or by hand). Tasks are placed longest
first on the host slot where they would finish earliest (LPT), so that the
hosts finish at about the same time; a task goes only to hosts whose time
limit it fits.

Usage: tools/slurm/fleet_scale_plan.py CALIBRATION_CSV OUTDIR
Writes OUTDIR/<host>.txt (task lines for load_sweep.sbatch, longest first;
joint-routing tasks carry their own --config) and prints the expected finish
time per host.
"""
import csv
import heapq
import os
import sys

SCALES = [2, 4, 8]
SEEDS = [42, 43, 44, 45, 46]
SHAPES = {  # name: (schedule at K = 1, requests per sample at K = 1)
    "ramp": ("10:15,30:15,60:15,100:15,150:15,200:15,100:15,30:15", 10200),
    "spikes": ("20:55,300:5", 5200),
    "diurnal": ("10:20,25:20,50:20,90:20,50:20,25:20", 5000),
    "twolevel": ("15:60,150:60", 9900),
    "low": ("5:40,15:40,30:40", 4000),
}
# Measured K = 1 runtimes of the unified runs, in ethnode minutes
# (fixed: ie350 job 885 x 0.93; joint: ethnode job 714).
BASE = {
    ("fixed", "ramp"): 7.7, ("fixed", "spikes"): 4.9, ("fixed", "diurnal"): 3.3,
    ("fixed", "twolevel"): 6.8, ("fixed", "low"): 2.6,
    ("joint", "ramp"): 16.6, ("joint", "spikes"): 7.7, ("joint", "diurnal"): 4.6,
    ("joint", "twolevel"): 16.7, ("joint", "low"): 3.2,
}
# name: (parallel slots, speed relative to ethnode, time limit in minutes)
HOSTS = {
    "ethnode": (16, 1.0, 6 * 60),
    "ie350": (4, 0.93, 12 * 60),
    "alijagepe": (4, 0.70, float("inf")),
}
SAFETY = 0.85  # use at most this share of a time limit


def main():
    calib_path, outdir = sys.argv[1], sys.argv[2]
    calib = {}
    for row in csv.DictReader(open(calib_path)):
        calib[(row["routing"], row["shape"], int(row["K"]))] = float(row["seconds"])

    # Missing calibration points (the slowest 8x runs) are extrapolated: going
    # from 4x to 8x cost on average GROWTH times the step from 2x to 4x, as
    # measured on the shapes where both steps finished.
    steps = [(calib[(r, sh, 8)] / calib[(r, sh, 4)]) / (calib[(r, sh, 4)] / calib[(r, sh, 2)])
             for (r, sh) in BASE if all((r, sh, k) in calib for k in (2, 4, 8))]
    growth = sum(steps) / len(steps) if steps else 1.25
    for (r, sh) in BASE:
        for k in (2, 4, 8):
            if (r, sh, k) not in calib:
                half = calib[(r, sh, k // 2)]
                quarter = calib.get((r, sh, k // 4), half / 3.0)
                calib[(r, sh, k)] = half * (half / quarter) * growth
                print(f"extrapolated {r} {sh} K={k}: {calib[(r, sh, k)]:.0f} s")

    tasks = []
    for (routing, shape), base in BASE.items():
        for k in SCALES:
            factor = calib[(routing, shape, k)] / calib[(routing, shape, 1)]
            for seed in SEEDS:
                tasks.append((base * factor, routing, shape, k, seed))
    tasks.sort(reverse=True)

    # One heap entry per slot: (finish time in minutes, host, slot).
    slots = [(0.0, host, i) for host, (n, _, _) in HOSTS.items() for i in range(n)]
    plan = {host: [] for host in HOSTS}
    for cost, routing, shape, k, seed in tasks:
        best = None
        for finish, host, i in slots:
            _, speed, limit = HOSTS[host]
            minutes = cost / speed
            if minutes > SAFETY * limit:
                continue
            if best is None or finish + minutes < best[0]:
                best = (finish + minutes, host, i, minutes)
        if best is None:
            sys.exit(f"no host can run {routing} {shape} K={k} ({cost:.0f} min)")
        end, host, i, minutes = best
        slots = [(end if (h, j) == (host, i) else f, h, j) for f, h, j in slots]
        plan[host].append((minutes, routing, shape, k, seed))

    os.makedirs(outdir, exist_ok=True)
    for host, items in plan.items():
        n, _, _ = HOSTS[host]
        finish = max((f for f, h, _ in slots if h == host), default=0.0)
        work = sum(m for m, *_ in items)
        print(f"{host:10s} {len(items):3d} tasks, {work / 60:6.1f} h of work on {n} slots, "
              f"done after about {finish / 60:4.1f} h; longest task {max((m for m, *_ in items), default=0) / 60:.1f} h")
        items.sort(reverse=True)  # longest first, as in the plan
        with open(os.path.join(outdir, f"{host}.txt"), "w") as f:
            for m, routing, shape, k, seed in items:
                schedule, n_prompts = SHAPES[shape]
                extra = " --config joint_routing --teacher-episodes 10" if routing == "joint" else ""
                f.write(f"55 {seed} --fleet-scale {k} --rate-schedule {schedule} --n-prompts {n_prompts}{extra}\n")

if __name__ == "__main__":
    main()
