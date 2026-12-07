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

Usage: mpc_plan.py > tasks.txt
"""
SHAPES = {  # name: (schedule at K = 1, requests per sample at K = 1)
    "ramp": ("10:15,30:15,60:15,100:15,150:15,200:15,100:15,30:15", 10200),
    "spikes": ("20:55,300:5", 5200),
    "diurnal": ("10:20,25:20,50:20,90:20,50:20,25:20", 5000),
    "twolevel": ("15:60,150:60", 9900),
}
SEEDS = [42, 43, 44]
JOINT = " --config joint_routing"


def scaled(schedule, k):
    return ",".join(f"{float(r) * k:g}:{s}" for r, s in (p.split(":") for p in schedule.split(",")))


def main():
    lines = []
    for k, horizons in ((4, (20,)), (1, (10, 20, 40))):  # long tasks first
        for routing in ("joint", "fixed"):
            for shape, (schedule, n) in SHAPES.items():
                for forecast in ("schedule", "persistence"):
                    for h in horizons:
                        for seed in SEEDS:
                            lines.append(
                                f"55 {seed} --fleet-scale {k} --rate-schedule {scaled(schedule, k)} "
                                f"--n-prompts {n * k}{JOINT if routing == 'joint' else ''} "
                                f"--mpc-forecast {forecast} --mpc-horizon {h}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
