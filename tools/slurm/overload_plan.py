#!/usr/bin/env python3
"""Task lists for the equal-difficulty (overload) runs on the 40-GPU fleet.

With --fleet-scale K the load grows in proportion to the fleet, but a larger
fleet absorbs random fluctuation better (more GPUs per tier share the queue),
so the joint-routing heuristics that missed deadlines on five GPUs barely miss
on 40. These runs raise the load on the 8x fleet by a further factor m, chosen
so that quality_earliest (the rule that always picks the quality model and the
earliest-finishing GPU) misses about as many deadlines as on five GPUs.

  calib  : one line per (shape, m) in M_GRID, seed 42, heuristics only (the
           meta-controller is trained for one episode, not used).
  main M : five seeds per shape at the chosen factors, meta-controller and
           switch search (the DQN is left out: on the 40-GPU fleet it loses
           to the best rule by 5-7x at proportional load).

Usage: overload_plan.py [k=K] calib > tasks.txt   (K: fleet scale, default 8)
       overload_plan.py main ramp=1.4 spikes=1.3 twolevel=1.5 > tasks.txt
       overload_plan.py split spikes=1.4 spikes=1.3 > tasks.txt
"""
import sys

K = 8
SHAPES = {  # name: (schedule at K = 1, requests per sample at K = 1)
    "ramp": ("10:15,30:15,60:15,100:15,150:15,200:15,100:15,30:15", 10200),
    "spikes": ("20:55,300:5", 5200),
    "twolevel": ("15:60,150:60", 9900),
}
# quality_earliest deadline misses on five GPUs (v8-shapes-joint, %).
TARGET = {"ramp": 27.2, "spikes": 19.3, "twolevel": 15.5}
M_GRID = [1.1, 1.2, 1.3, 1.4, 1.5, 1.7, 2.0]
SEEDS = [42, 43, 44, 45, 46]
JOINT = "--config joint_routing --teacher-episodes 10"


def line(seed, shape, m, learners, extra=""):
    schedule, n = SHAPES[shape]
    scaled = ",".join(f"{float(r) * m:g}:{s}" for r, s in (p.split(":") for p in schedule.split(",")))
    return (f"55 {seed} --fleet-scale {K} --rate-schedule {scaled} --n-prompts {round(n * m)} "
            f"{JOINT} --learners {learners}{extra}")


def main():
    global K
    args = sys.argv[1:]
    if args and args[0].startswith("k="):  # fleet scale, default 8
        K, args = int(args[0][2:]), args[1:]
    sys.argv = [sys.argv[0]] + args
    mode = sys.argv[1]
    if mode == "calib":
        for shape in SHAPES:
            for m in M_GRID:
                print(line(42, shape, m, "meta", " --meta-episodes 1 --validation-streams 1"))
    elif mode in ("main", "split"):
        # split: meta-controller and switch search as separate tasks, so that
        # each fits ethnode's 6 h limit (meta parts first: they are longer).
        factors = [a.split("=") for a in sys.argv[2:]]
        parts = ["meta,switch"] if mode == "main" else ["meta", "switch"]
        for part in parts:
            for shape, m in factors:
                for seed in SEEDS:
                    print(line(seed, shape, float(m), part))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
