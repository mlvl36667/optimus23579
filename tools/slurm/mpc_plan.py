#!/usr/bin/env python3
"""Task list for the model predictive control (MPC) reference.

The MPC controller (--learners mpc, src/mpc.cpp) plans every 2 s by
simulating each heuristic arm ahead from the real fleet state. Nothing is
trained; the seed only sets the sampled future arrivals. Each task evaluates
the heuristics and the MPC on the five common test streams and under the
generalisation perturbations (submit_mpc.sh adds --eval-perturb).

  5 GPUs  (K = 1): forecast schedule | persistence, horizon 10 | 20 | 40 s
  20 GPUs (K = 4): forecast schedule | persistence, horizon 20 s
Four time-varying shapes, fixed model and joint routing, seeds 42-44.

mpc_plan.py robust: forecast-level robustness at 5 GPUs, fixed model, 20 s
horizon (the schedule forecast lost up to +100 % on spikes when the real
level was 20 % above the forecast):
  spread20-max   samples at 0.8 / 1.0 / 1.2 x the schedule, worst case
  spread20-mean  the same samples, mean cost
  spread30-max   0.7 / 1.0 / 1.3 x, worst case
  fc-max         larger of schedule and last-10-s rate, 4 samples

mpc_plan.py scale2: 10 GPUs (K = 2), fixed model, 20 s horizon, the schedule
forecast and spread20-mean, four shapes, seeds 42-44 (the 20-GPU MPC was
too slow to run).

--fleet-scale K already multiplies the rates and the number of prompts by K,
so the schedules and prompt counts here are the five-GPU ones. (Before this
fix the K > 1 tasks scaled them twice, i.e. ran at K times the proportional
load; the first scale2 results, benchmarks/mpc-scale2*, are such runs.)

Usage: mpc_plan.py [robust | scale2] > tasks.txt
"""
import sys

ROBUST = {
    "spread20-max": "--mpc-forecast schedule --mpc-samples 3 --mpc-level-spread 0.2 --mpc-risk max",
    "spread20-mean": "--mpc-forecast schedule --mpc-samples 3 --mpc-level-spread 0.2 --mpc-risk mean",
    "spread30-max": "--mpc-forecast schedule --mpc-samples 3 --mpc-level-spread 0.3 --mpc-risk max",
    "fc-max": "--mpc-forecast max --mpc-samples 4",
}
SHAPES = {  # name: (schedule at K = 1, requests per sample at K = 1)
    "ramp": ("10:15,30:15,60:15,100:15,150:15,200:15,100:15,30:15", 10200),
    "spikes": ("20:55,300:5", 5200),
    "diurnal": ("10:20,25:20,50:20,90:20,50:20,25:20", 5000),
    "twolevel": ("15:60,150:60", 9900),
}
SEEDS = [42, 43, 44]
JOINT = " --config joint_routing"



def main():
    lines = []
    if sys.argv[1:] == ["scale2"]:
        for shape, (schedule, n) in SHAPES.items():
            for variant in ("--mpc-forecast schedule --mpc-samples 4", ROBUST["spread20-mean"]):
                for seed in SEEDS:
                    lines.append(f"55 {seed} --fleet-scale 2 --rate-schedule {schedule} "
                                 f"--n-prompts {n} --mpc-horizon 20 {variant}")
        print("\n".join(lines))
        return
    if sys.argv[1:] == ["robust"]:
        for shape, (schedule, n) in SHAPES.items():
            for variant in ROBUST.values():
                for seed in SEEDS:
                    lines.append(f"55 {seed} --fleet-scale 1 --rate-schedule {schedule} --n-prompts {n} "
                                 f"--mpc-horizon 20 {variant}")
        print("\n".join(lines))
        return
    for k, horizons in ((4, (20,)), (1, (10, 20, 40))):  # long tasks first
        for routing in ("joint", "fixed"):
            for shape, (schedule, n) in SHAPES.items():
                for forecast in ("schedule", "persistence"):
                    for h in horizons:
                        for seed in SEEDS:
                            lines.append(
                                f"55 {seed} --fleet-scale {k} --rate-schedule {schedule} "
                                f"--n-prompts {n}{JOINT if routing == 'joint' else ''} "
                                f"--mpc-forecast {forecast} --mpc-horizon {h}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
