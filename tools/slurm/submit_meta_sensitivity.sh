#!/bin/bash
# Sensitivity of the meta-controller's gain over the best fixed heuristic
# (fixed-model routing, SLO objective). Each group is one array job via
# submit_load_sweep.sh; every task trains the meta-controller (load forecast
# 10 s), tunes the scheduled-switch reference and evaluates all heuristics.
# The DQN is trained for 2 episodes only (not competitive here; ignore it).
#
# Usage: tools/slurm/submit_meta_sensitivity.sh GROUP [OUTROOT]
#   spikes  spike height {100,200,300,500}/s x length {2,5,10,20} s on 20/s, 60 s cycle
#   ramp    ramp 10..PEAK..30 with PEAK {100,200,300}/s x step {5,15,30} s
#   wake    wake latency/energy x{0.5,2} on spike 300/s x 5 s and ramp 200/s x 15 s
# Environment: SEEDS (default "42 43 44 45 46"), MAX_PARALLEL, BIN, as in submit_load_sweep.sh.
set -euo pipefail
GROUP=${1:?usage: submit_meta_sensitivity.sh spikes|ramp|wake [OUTROOT]}
ROOT=${2:-benchmarks}

# n-prompts covering about two minutes of arrivals (at least two spike cycles).
VARIANTS=$(python3 - "${GROUP}" <<'PY'
import math, sys
group = sys.argv[1]
def spike(height, length, extra=""):
    cycle = 60
    schedule = f"20:{cycle - length},{height}:{length}"
    n = 2 * (20 * (cycle - length) + height * length)
    return f"--rate-schedule {schedule} --n-prompts {n}{extra}"
def ramp(peak, step, extra=""):
    rates = [10, 30, 60, 100, 150, peak, 100, 30]
    if peak <= 150:  # keep the ramp monotone up to the peak
        rates = [10, 30, 60, min(80, peak - 10), peak, 80 if peak > 80 else 30, 30]
    schedule = ",".join(f"{r}:{step}" for r in rates)
    cycles = max(1, math.ceil(120 / (step * len(rates))))
    n = int(cycles * step * sum(rates))
    return f"--rate-schedule {schedule} --n-prompts {n}{extra}"
if group == "spikes":
    v = [spike(h, l) for h in (100, 200, 300, 500) for l in (2, 5, 10, 20)]
elif group == "ramp":
    v = [ramp(p, s) for p in (100, 200, 300) for s in (5, 15, 30)]
elif group == "wake":
    v = [f(*args, extra=f" --wake-scale {w}") for w in (0.5, 2)
         for f, args in ((spike, (300, 5)), (ramp, (200, 15)))]
else:
    sys.exit(f"unknown group {group}")
print(";".join(v))
PY
)

export EXTRA_ARGS="--objective slo --episodes 2 --decision-credit --request-energy --gpu-features \
--hybrid-actions --meta --meta-episodes 400 --select-every 10 --meta-forecast 10"
export VARIANTS SEEDS="${SEEDS:-42 43 44 45 46}" JOB_NAME="sens-${GROUP}"
export BIN="${BIN:-./build-joint/llm_benchmark}"
exec bash tools/slurm/submit_load_sweep.sh "${ROOT}/sens-${GROUP}" 55
