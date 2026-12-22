#!/bin/bash
# MPC reference runs (tools/slurm/mpc_plan.py): one array job.
#   tools/slurm/submit_mpc.sh PLAN OUTDIR SLOTS
# Heuristics and the MPC controller on the five common test streams, plus the
# generalisation perturbations. Nothing is trained (--learners mpc).
set -euo pipefail
PLAN=${1:?usage: submit_mpc.sh PLAN OUTDIR SLOTS}
OUT=${2:?usage: submit_mpc.sh PLAN OUTDIR SLOTS}
SLOTS=${3:?usage: submit_mpc.sh PLAN OUTDIR SLOTS}
if sinfo -h -p gpu -o %P 2>/dev/null | grep -q gpu; then
  SITE="--account=hallgatok --qos=hallgato_qos --partition=gpu --time=7-00:00:00"
elif sinfo -h -p main -o %P 2>/dev/null | grep -q main; then
  SITE="--time=$(sinfo -h -p main -o %l | head -1)"  # infinite on alijagepe, 7 days on thinkpad
else
  SITE="--time=7-00:00:00"
fi
BIN=${BIN:-./build-mpc/llm_benchmark}
[ -x "${BIN}" ] || { echo "no binary ${BIN}" >&2; exit 1; }
PERTURB=$(python3 -c "import sys; sys.path.insert(0, 'tools/slurm'); import generalisation_plan as g; print(g.PERTURB)")
N=$(wc -l < "${PLAN}")
mkdir -p "${OUT}" logs
cp "${PLAN}" "${OUT}/tasks.txt"
# LEARNERS=none MORE_ARGS=--split-rules NO_PERTURB=1 gives the heuristics-only split runs.
[ -n "${NO_PERTURB:-}" ] && PERTURB_ARGS="" || PERTURB_ARGS="--eval-perturb ${PERTURB}"
export EXTRA_ARGS="--objective slo --episodes 40 --decision-credit --request-energy --gpu-features \
--hybrid-actions --meta --learners ${LEARNERS:-mpc} --mpc-samples 4 ${PERTURB_ARGS} ${MORE_ARGS:-}"
export STREAM_S=10
# shellcheck disable=SC2086  # SITE is a list of flags
sbatch --parsable ${SITE} --mem="${MEM:-600M}" --job-name="${JOB:-mpc}" --array="0-$((N - 1))%${SLOTS}" \
  --export=ALL,TASKS="${OUT}/tasks.txt",OUT="${OUT}",BIN="${BIN}",CONFIG=fixed_small_routing_heavy \
  tools/slurm/load_sweep.sbatch
