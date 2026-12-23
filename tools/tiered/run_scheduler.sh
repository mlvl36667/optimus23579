#!/bin/bash
# Runs the optimised scheduler (DQN + meta-controller with checkpoint selection, as in
# tools/slurm/submit_unified.sh) and the heuristics on a tiered-memory fleet.
#
# Usage: tools/tiered/run_scheduler.sh SCENARIO OUTDIR
#   qwen3      Qwen3-30B-A3B on 2 SMALL + 2 MEDIUM + 1 LARGE nodes with 64 GB RAM each,
#              10 s target, load from 1 to 12 requests/s (the LARGE node alone saturates near 7)
#   qwen3heavy the same fleet and model at 2.5 times the load (3 to 30 requests/s): the hybrid nodes are needed
#   gptoss120b gpt-oss-120b (63 GB) on the same fleet, 20 s target, load from 0.2 to 2 requests/s (overloads the fleet)
#   gptoss120blight  the same at half the load, 0.1 to 1 requests/s
# Environment: SEEDS (default "42 43 44"), PARALLEL (default 3), BIN, EXTRA (more flags).
# One JSON per run: OUTDIR/<variant>/seed<N>/<config>_masked.json
set -euo pipefail
SCENARIO=${1:?usage: run_scheduler.sh SCENARIO OUTDIR}
OUT=${2:?usage: run_scheduler.sh SCENARIO OUTDIR}
BIN=${BIN:-./build-tiered/llm_benchmark}
SEEDS=${SEEDS:-42 43 44}
PARALLEL=${PARALLEL:-3}
case "${SCENARIO}" in
  qwen3)
    CONFIG=tiered_qwen3_routing
    LOAD="--rate-schedule 1:60,4:60,8:40,12:30,2:40 --n-prompts 1060 --latency-target 10 --miss-penalty-mwh 500" ;;
  qwen3heavy)
    CONFIG=tiered_qwen3_routing
    LOAD="--rate-schedule 3:60,10:60,20:40,30:30,5:40 --n-prompts 2680 --latency-target 10 --miss-penalty-mwh 500" ;;
  gptoss120b)
    CONFIG=tiered_gptoss120b_routing
    LOAD="--rate-schedule 0.2:180,0.6:180,1.2:120,2:90,0.4:120 --n-prompts 516 --latency-target 20 --miss-penalty-mwh 1500" ;;
  gptoss120blight)
    CONFIG=tiered_gptoss120b_routing
    LOAD="--rate-schedule 0.1:180,0.3:180,0.6:120,1:90,0.2:120 --n-prompts 258 --latency-target 20 --miss-penalty-mwh 1500" ;;
  *) echo "unknown scenario ${SCENARIO}" >&2; exit 1 ;;
esac
# The meta-controller's rate bins were set for a fleet serving hundreds of requests/s.
RATE_REF=${RATE_REF:-0.02}
BASE="--objective slo --mask-free-slot --beta-d 0.641 --episodes 40 --decision-credit --request-energy --gpu-features --hybrid-actions \
--meta --meta-episodes 400 --select-every 10 --validation-streams 8 --rate-reference-scale ${RATE_REF} \
--eval-streams 5 ${EXTRA:-}"
VARIANTS=("forecast10:--meta-forecast 10" "noforecast:--meta-period 2")

jobs=()
for v in "${VARIANTS[@]}"; do
  name=${v%%:*}; flags=${v#*:}
  for seed in ${SEEDS}; do
    dir="${OUT}/${name}/seed${seed}"
    mkdir -p "${dir}"
    jobs+=("OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ${BIN} --config ${CONFIG} --dqn-routing masked --training-seed ${seed} ${LOAD} ${BASE} ${flags} --outdir ${dir} > ${dir}/run.log 2>&1")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P "${PARALLEL}" -I{} bash -c '{}'
echo "SCHEDULER_RUNS_DONE"
