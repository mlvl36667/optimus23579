#!/bin/bash
# Generalisation of the switch plan: train (meta-controller, switch search),
# evaluate on the nominal load and on perturbed loads (--eval-perturb).
# Task lists: tools/slurm/generalisation_plan.py -> plans/generalisation/<host>.txt
#   tools/slurm/submit_generalisation.sh HOST [OUTROOT]
# Needs the binary built from a tree with --eval-perturb (default
# ./build-perturb/llm_benchmark). Results: OUTROOT/generalisation.
set -euo pipefail
HOST=${1:?usage: submit_generalisation.sh HOST [OUTROOT]}
ROOT=${2:-benchmarks}
PLAN=tools/slurm/plans/generalisation/${HOST}.txt
PERTURB=$(python3 -c "import sys; sys.path.insert(0, 'tools/slurm'); import generalisation_plan as g; print(g.PERTURB)")
case "${HOST}" in
  ethnode)   SLOTS=8; SITE="--time=7-00:00:00" ;;
  ie350)     SLOTS=4; SITE="--account=hallgatok --qos=hallgato_qos --partition=gpu --time=7-00:00:00" ;;
  alijagepe) SLOTS=4; SITE="--time=UNLIMITED" ;;
  *) echo "unknown host ${HOST}" >&2; exit 1 ;;
esac
OUT="${ROOT}/generalisation"
BIN=${BIN:-./build-perturb/llm_benchmark}
[ -x "${BIN}" ] || { echo "no binary ${BIN}" >&2; exit 1; }
N=$(wc -l < "${PLAN}")
mkdir -p "${OUT}" logs
cp "${PLAN}" "${OUT}/tasks.txt"
export EXTRA_ARGS="--objective slo --episodes 40 --decision-credit --request-energy --gpu-features \
--hybrid-actions --meta --meta-episodes 400 --select-every 10 --validation-streams 8 --meta-forecast 10 \
--eval-perturb ${PERTURB}"
export STREAM_S=10
# shellcheck disable=SC2086  # SITE is a list of flags
JOB=$(sbatch --parsable ${SITE} --mem="${MEM:-600M}" --job-name="generalisation" --array="0-$((N - 1))%${MAX_PARALLEL:-${SLOTS}}" \
  --export=ALL,TASKS="${OUT}/tasks.txt",OUT="${OUT}",BIN="${BIN}",CONFIG=fixed_small_routing_heavy \
  tools/slurm/load_sweep.sbatch)
printf '{"job_id": "%s", "job_name": "generalisation", "tasks": "%s", "perturb": "%s", "host": "%s", "submitted": "%s"}\n' \
  "${JOB}" "${OUT}/tasks.txt" "${PERTURB}" "$(hostname)" "$(date -Iseconds)" > "${OUT}/job.json"
echo "Submitted batch job ${JOB} (${N} tasks on ${HOST})"
