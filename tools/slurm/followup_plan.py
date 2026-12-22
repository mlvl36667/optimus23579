#!/usr/bin/env python3
"""Task lists for the follow-up runs after the fluid lower bound (Dec 2026).

  split   heuristics only (--learners none --split-rules): AGF and EC on the
          fleet split into K parts of five GPUs, K = 2, 4, 8, four shapes,
          nominal load. Tests whether a K-fold fleet can reach the five-GPU
          cost per request.
  shifts  fixed model, robust MPC (levels 0.8/1/1.2) plus two samples of the
          schedule shifted by -5 and +5 s (--mpc-shifts), 5 and 10 GPUs, four
          shapes, seeds 42-44, with the generalisation perturbations.
  mpc20   fixed model, 20 GPUs (K = 4) at proportional load, schedule and
          robust MPC, four shapes, seeds 42-44, with perturbations.
  shifts20  fixed model, 20 GPUs (K = 4) at proportional load, robust MPC
          with the shifted samples (-5, +5 s), four shapes, seeds 42-44, with
          perturbations.
  warm    joint routing, 5 GPUs, robust MPC with and without the warm
          reserve (0, 2, 5 GPUs), four shapes, seeds 42-44, nominal load.

Schedules and prompt counts are the five-GPU ones; --fleet-scale K scales
them. Usage: followup_plan.py split|shifts|mpc20|shifts20|warm > tasks.txt
"""
import sys

SHAPES = {
    "ramp": ("10:15,30:15,60:15,100:15,150:15,200:15,100:15,30:15", 10200),
    "spikes": ("20:55,300:5", 5200),
    "diurnal": ("10:20,25:20,50:20,90:20,50:20,25:20", 5000),
    "twolevel": ("15:60,150:60", 9900),
}
SEEDS = [42, 43, 44]
SCHEDULE = "--mpc-forecast schedule --mpc-samples 4"
ROBUST = "--mpc-forecast schedule --mpc-samples 3 --mpc-level-spread 0.2 --mpc-risk mean"


def task(k, shape, seed, extra=""):
    schedule, n = SHAPES[shape]
    return f"55 {seed} --fleet-scale {k} --rate-schedule {schedule} --n-prompts {n} --mpc-horizon 20 {extra}".rstrip()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    lines = []
    if mode == "split":
        lines = [task(k, s, 42) for k in (8, 4, 2) for s in SHAPES]
    elif mode == "shifts":
        lines = [task(k, s, seed, ROBUST + " --mpc-shifts -5,5") for k in (2, 1) for s in SHAPES for seed in SEEDS]
    elif mode == "mpc20":
        lines = [task(4, s, seed, v) for s in SHAPES for v in (ROBUST, SCHEDULE) for seed in SEEDS]
    elif mode == "shifts20":
        lines = [task(4, s, seed, ROBUST + " --mpc-shifts -5,5") for s in SHAPES for seed in SEEDS]
    elif mode == "warm":
        lines = [task(1, s, seed, f"--config joint_routing {ROBUST}{w}")
                 for s in SHAPES for w in (" --mpc-warm 0,2,5", "") for seed in SEEDS]
    else:
        sys.exit(__doc__)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
