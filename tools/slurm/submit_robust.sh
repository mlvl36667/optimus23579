#!/bin/bash
# Robust-training sweep (tools/slurm/robust_plan.py): one array per variant.
#   tools/slurm/submit_robust.sh HOST VARIANT [OUTROOT]     VARIANT: nominal | robust
# nominal: trained on the nominal load; robust: --train-perturb TRAIN. Both are
# evaluated under generalisation_plan.PERTURB and record the heuristics'
# validation rewards. Results: OUTROOT/robust/<variant>.
set -euo pipefail
HOST=${1:?usage: submit_robust.sh HOST VARIANT [OUTROOT]}
VARIANT=${2:?usage: submit_robust.sh HOST VARIANT [OUTROOT]}
ROOT=${3:-benchmarks}
PLAN=tools/slurm/plans/robust/${HOST}-${VARIANT}.txt
[ -s "${PLAN}" ] || { echo "no task plan ${PLAN}" >&2; exit 1; }
PERTURB=$(python3 -c "import sys; sys.path.insert(0, 'tools/slurm'); import generalisation_plan as g; print(g.PERTURB)")
TRAIN=$(python3 -c "import sys; sys.path.insert(0, 'tools/slurm'); import robust_plan as r; print(r.TRAIN)")
case "${VARIANT}" in
  nominal) TRAIN_ARGS="" ;;
  robust)  TRAIN_ARGS="--train-perturb ${TRAIN}" ;;
  *) echo "unknown variant ${VARIANT}" >&2; exit 1 ;;
esac
case "${HOST}" in
  ethnode)   SLOTS=8; SITE="--time=7-00:00:00" ;;
  ie350)     SLOTS=4; SITE="--account=hallgatok --qos=hallgato_qos --partition=gpu --time=7-00:00:00" ;;
  alijagepe) SLOTS=4; SITE="--time=UNLIMITED" ;;
  *) echo "unknown host ${HOST}" >&2; exit 1 ;;
esac
OUT="${ROOT}/robust/${VARIANT}"
BIN=${BIN:-./build-perturb/llm_benchmark}
[ -x "${BIN}" ] || { echo "no binary ${BIN}" >&2; exit 1; }
N=$(wc -l < "${PLAN}")
mkdir -p "${OUT}" logs
cp "${PLAN}" "${OUT}/tasks.txt"
export EXTRA_ARGS="--objective slo --episodes 40 --decision-credit --request-energy --gpu-features \
--hybrid-actions --meta --meta-episodes 400 --select-every 10 --validation-streams 8 --meta-forecast 10 \
--eval-perturb ${PERTURB} ${TRAIN_ARGS}"
export STREAM_S=10
# shellcheck disable=SC2086  # SITE is a list of flags
JOB=$(sbatch --parsable ${SITE} --mem="${MEM:-600M}" --job-name="robust-${VARIANT}" --array="0-$((N - 1))%${SLOTS}" \
  --export=ALL,TASKS="${OUT}/tasks.txt",OUT="${OUT}",BIN="${BIN}",CONFIG=fixed_small_routing_heavy \
  tools/slurm/load_sweep.sbatch)
printf '{"job_id": "%s", "variant": "%s", "tasks": "%s", "extra_args": "%s", "host": "%s", "submitted": "%s"}\n' \
  "${JOB}" "${VARIANT}" "${OUT}/tasks.txt" "${EXTRA_ARGS}" "$(hostname)" "$(date -Iseconds)" > "${OUT}/job.json"
echo "Submitted batch job ${JOB} (${N} ${VARIANT} tasks on ${HOST})"
