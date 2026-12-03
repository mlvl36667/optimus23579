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
# name: (parallel slots, speed relative to ethnode, time limit in minutes,
#        share of the limit a planned task may use)
HOSTS = {
    "ethnode": (8, 1.0, 6 * 60, 0.85),  # 16 hardware threads, 8 cores; SLURM allocates cores
    "ie350": (4, 0.93, 12 * 60, 0.90),
    "alijagepe": (4, 0.70, float("inf"), 1.0),
}
SAFETY = 0.85
# A task longer than SPLIT_ABOVE minutes runs in parts (--learners), each of
# which also evaluates the heuristics; every learner's result is the same as in
# a single run. Shares of the runtime in the K = 1 joint ramp run: DQN 54%,
# meta-controller 20%, switch search 22%, evaluation 4% (paid by every part).
SPLIT_ABOVE = SAFETY * 6 * 60
SHARE = {"dqn": 0.54, "meta": 0.20, "switch": 0.22}
EVAL = 0.04


def parts(cost):
    """Split a task into the fewest parts that fit SPLIT_ABOVE."""
    for split in (["dqn,meta,switch"], ["dqn", "meta,switch"], ["dqn", "meta", "switch"]):
        out = [(cost * (sum(SHARE[p] for p in part.split(",")) + EVAL), part) for part in split]
        if max(c for c, _ in out) <= SPLIT_ABOVE or len(split) == 3:
            return [(c, "all" if len(split) == 1 else part) for c, part in out]


def main():
    calib_path, outdir = sys.argv[1], sys.argv[2]
    calib = {}
    for row in csv.DictReader(open(calib_path)):
        calib[(row["routing"], row["shape"], int(row["K"]))] = float(row["seconds"])

    # Missing 2x/4x points of one routing take the scaling of the same shape
    # under the other routing (the shape, not the routing, sets the scaling).
    for (r, sh) in BASE:
        other = "joint" if r == "fixed" else "fixed"
        for k in (2, 4):
            if (r, sh, k) not in calib and (other, sh, k) in calib:
                calib[(r, sh, k)] = calib[(r, sh, 1)] * calib[(other, sh, k)] / calib[(other, sh, 1)]
                print(f"from {other}: {r} {sh} K={k}: {calib[(r, sh, k)]:.0f} s")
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
                for cost, part in parts(base * factor):
                    tasks.append((cost, routing, shape, k, seed, part))
    tasks.sort(reverse=True)

    # One heap entry per slot: (finish time in minutes, host, slot).
    slots = [(0.0, host, i) for host, (n, *_) in HOSTS.items() for i in range(n)]
    plan = {host: [] for host in HOSTS}
    for cost, routing, shape, k, seed, part in tasks:
        best = None
        for finish, host, i in slots:
            _, speed, limit, safety = HOSTS[host]
            minutes = cost / speed
            if minutes > safety * limit:
                continue
            if best is None or finish + minutes < best[0]:
                best = (finish + minutes, host, i, minutes)
        if best is None:
            sys.exit(f"no host can run {routing} {shape} K={k} ({cost:.0f} min)")
        end, host, i, minutes = best
        slots = [(end if (h, j) == (host, i) else f, h, j) for f, h, j in slots]
        plan[host].append((minutes, routing, shape, k, seed, part))

    os.makedirs(outdir, exist_ok=True)
    for host, items in plan.items():
        n = HOSTS[host][0]
        finish = max((f for f, h, _ in slots if h == host), default=0.0)
        work = sum(m for m, *_ in items)
        print(f"{host:10s} {len(items):3d} tasks, {work / 60:6.1f} h of work on {n} slots, "
              f"done after about {finish / 60:4.1f} h; longest task {max((m for m, *_ in items), default=0) / 60:.1f} h")
        items.sort(reverse=True)  # longest first, as in the plan
        with open(os.path.join(outdir, f"{host}.minutes"), "w") as f:
            f.write("".join(f"{m:.1f}\n" for m, *_ in items))
        with open(os.path.join(outdir, f"{host}.txt"), "w") as f:
            for m, routing, shape, k, seed, part in items:
                schedule, n_prompts = SHAPES[shape]
                extra = " --config joint_routing --teacher-episodes 10" if routing == "joint" else ""
                if part != "all":
                    extra += f" --learners {part}"
                f.write(f"55 {seed} --fleet-scale {k} --rate-schedule {schedule} --n-prompts {n_prompts}{extra}\n")

if __name__ == "__main__":
    main()
