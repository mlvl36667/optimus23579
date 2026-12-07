#!/bin/bash
# Equal-difficulty runs (tools/slurm/overload_plan.py): one array per plan file.
#   tools/slurm/submit_overload.sh PLAN OUTDIR SLOTS
# Same learner settings as the fleet-scale sweep; results: OUTDIR/r55_<task args>.
set -euo pipefail
PLAN=${1:?usage: submit_overload.sh PLAN OUTDIR SLOTS}
OUT=${2:?usage: submit_overload.sh PLAN OUTDIR SLOTS}
SLOTS=${3:?usage: submit_overload.sh PLAN OUTDIR SLOTS}
if sinfo -h -p gpu -o %P 2>/dev/null | grep -q gpu; then
  SITE="--account=hallgatok --qos=hallgato_qos --partition=gpu --time=7-00:00:00"
elif sinfo -h -p main -o %P 2>/dev/null | grep -q main; then
  SITE="--time=UNLIMITED"
else
  SITE="--time=7-00:00:00"
fi
BIN=${BIN:-./build-perturb/llm_benchmark}
[ -x "${BIN}" ] || { echo "no binary ${BIN}" >&2; exit 1; }
N=$(wc -l < "${PLAN}")
mkdir -p "${OUT}" logs
cp "${PLAN}" "${OUT}/tasks-$(basename "${PLAN}")"
export EXTRA_ARGS="--objective slo --episodes 40 --decision-credit --request-energy --gpu-features \
--hybrid-actions --meta --meta-episodes 400 --select-every 10 --validation-streams 8 --meta-forecast 10"
export STREAM_S=10
# shellcheck disable=SC2086  # SITE is a list of flags
sbatch --parsable ${SITE} --mem="${MEM:-600M}" --job-name="overload-$(basename "${PLAN}" .txt)" \
  --array="0-$((N - 1))%${SLOTS}" \
  --export=ALL,TASKS="${OUT}/tasks-$(basename "${PLAN}")",OUT="${OUT}",BIN="${BIN}",CONFIG=fixed_small_routing_heavy \
  tools/slurm/load_sweep.sbatch
