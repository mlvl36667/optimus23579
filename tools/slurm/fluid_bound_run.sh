#!/bin/bash
# Fluid lower bound (tools/fluid_bound.py) for the MPC load shapes.
#   tools/slurm/fluid_bound_run.sh OUTDIR [PROCS]
# Dumps the evaluation streams of the four shapes on 5 and 10 GPUs (nominal
# and the generalisation perturbations) with the same flags as the MPC and
# generalisation tasks, then solves one linear program per stream.
# Writes OUTDIR/<shape>_k<K>/streams/*.csv and OUTDIR/bounds.jsonl.
set -euo pipefail
OUT=${1:?usage: fluid_bound_run.sh OUTDIR [PROCS]}
PROCS=${2:-4}
BIN=${BIN:-./build-mpc/llm_benchmark}
PERTURB_LIST=$(python3 -c "import sys; sys.path.insert(0, 'tools/slurm'); import generalisation_plan as g; print(g.PERTURB)")
declare -A SHAPES=(
  [ramp]="10:15,30:15,60:15,100:15,150:15,200:15,100:15,30:15 10200"
  [spikes]="20:55,300:5 5200"
  [diurnal]="10:20,25:20,50:20,90:20,50:20,25:20 5000"
  [twolevel]="15:60,150:60 9900"
)
# KS="4 8" NO_PERTURB=1 for the nominal load of larger fleets only.
[ -n "${NO_PERTURB:-}" ] && PERTURB_ARGS="" || PERTURB_ARGS="--eval-perturb ${PERTURB_LIST}"
mkdir -p "${OUT}"
for shape in "${!SHAPES[@]}"; do
  read -r schedule n <<< "${SHAPES[$shape]}"
  for k in ${KS:-1 2}; do
    dir="${OUT}/${shape}_k${k}"
    [ -f "${dir}/streams/nominal_4.csv" ] && continue
    LLM_DUMP_EVAL_STREAMS="${dir}/streams" "${BIN}" --config fixed_small_routing_heavy \
      --dqn-routing masked --mask-free-slot --beta-d 0.641 --training-seed 42 --eval-streams 5 \
      --mean-interarrival 0.01818181818181818 --n-prompts "${n}" --episodes 40 --outdir "${dir}/unused" \
      --objective slo ${PERTURB_ARGS} --fleet-scale "${k}" --rate-schedule "${schedule}" \
      > "${dir}.dump.log" 2>&1
  done
done
find "${OUT}" -name "*.csv" -path "*streams*" | sort -r | \
  xargs -P "${PROCS}" -I{} sh -c 'k=$(echo {} | sed "s/.*_k\([0-9]\)\/.*/\1/"); \
    python3 tools/fluid_bound.py {} --gpus $((2*k)),$((2*k)),$((k))' > "${OUT}/bounds.jsonl"
echo "done $(wc -l < "${OUT}/bounds.jsonl") bounds"
