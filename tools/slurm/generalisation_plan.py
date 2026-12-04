#!/usr/bin/env python3
"""Task lists for the generalisation runs of the switch plan.

The switch plan (and the meta-controller's 10 s forecast) is chosen for the
nominal load schedule. Here every run trains as in the unified runs (meta-
controller and switch search; the DQN is left out), evaluates on the nominal
load, and then again under perturbed loads (--eval-perturb): the plan keeps
switching by the nominal time of day while the arrivals follow a schedule
that is shifted in time or has a lower or higher peak or overall level. The
heuristics see the same perturbed arrivals, so the comparison stays fair.

Settings: fixed model and joint routing, four time-varying shapes, five
seeds, on the five-GPU fleet and on the 20-GPU fleet (--fleet-scale 4).

Usage: generalisation_plan.py OUTDIR   (writes OUTDIR/<host>.txt)
The perturbation list (PERTURB) is the same for every task and goes into
EXTRA_ARGS at submission (submit_generalisation.sh), not into the task lines,
which name the result directories.
"""
import os
import sys

SHAPES = {  # name: (schedule at K = 1, requests per sample at K = 1)
    "ramp": ("10:15,30:15,60:15,100:15,150:15,200:15,100:15,30:15", 10200),
    "spikes": ("20:55,300:5", 5200),
    "diurnal": ("10:20,25:20,50:20,90:20,50:20,25:20", 5000),
    "twolevel": ("15:60,150:60", 9900),
}
SEEDS = [42, 43, 44, 45, 46]
PERTURB = "shift:-10,shift:-5,shift:5,shift:10,peak:0.8,peak:1.2,level:0.8,level:1.2"
JOINT = " --config joint_routing --teacher-episodes 10"


def line(seed, shape, k, joint):
    schedule, n = SHAPES[shape]
    scale = f" --fleet-scale {k}" if k > 1 else ""
    return (f"55 {seed}{scale} --rate-schedule {schedule} --n-prompts {n}"
            f"{JOINT if joint else ''} --learners meta,switch")


def main():
    out = sys.argv[1]
    hosts = {"ethnode": [], "ie350": [], "alijagepe": []}
    for seed in SEEDS:
        # 20-GPU joint ramp and two-level runs are the longest (several hours):
        # hosts without ethnode's 6 h limit.
        for shape in ("ramp", "twolevel"):
            hosts["ie350" if shape == "ramp" else "alijagepe"].append(line(seed, shape, 4, True))
        for shape in ("spikes", "diurnal"):
            hosts["ethnode"].append(line(seed, shape, 4, True))
        for shape in SHAPES:
            hosts["ethnode"].append(line(seed, shape, 4, False))
            hosts["ethnode"].append(line(seed, shape, 1, True))
            hosts["ie350" if shape in ("ramp", "spikes") else "alijagepe"].append(line(seed, shape, 1, False))
    os.makedirs(out, exist_ok=True)
    for host, lines in hosts.items():
        with open(os.path.join(out, f"{host}.txt"), "w") as f:
            f.write("".join(l + "\n" for l in lines))
        print(f"{host:10s} {len(lines)} tasks")


if __name__ == "__main__":
    main()
