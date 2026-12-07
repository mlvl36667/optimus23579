#!/bin/bash
# Fleet-scale sweep: the five load shapes of the unified runs (fixed model and
# joint routing, meta-controller with the 10 s forecast, eight validation
# samples) on fleets of 2x, 4x and 8x the five-GPU fleet (--fleet-scale K
# scales the GPUs of every tier, the load, and the requests per sample).
# K = 1 is the existing v8-shapes-* data.
#
# The tasks are split over the hosts by tools/slurm/fleet_scale_plan.py, which
# writes tools/slurm/plans/fleet-scale/<host>.txt. Run this script on each host:
#   tools/slurm/submit_fleet_scale.sh HOST [OUTROOT]
# HOST is ethnode, ie350 or alijagepe. Results go to OUTROOT/fleet-scale
# (default OUTROOT: benchmarks), one directory per task setting.
# Environment: MAX_PARALLEL (default: the host's slots in the plan), MEM, BIN.
set -euo pipefail
HOST=${1:?usage: submit_fleet_scale.sh HOST [OUTROOT]}
ROOT=${2:-benchmarks}
PLAN=tools/slurm/plans/fleet-scale/${HOST}.txt
[ -s "${PLAN}" ] || { echo "no task plan ${PLAN}" >&2; exit 1; }
case "${HOST}" in
  ethnode)   SLOTS=8;  SITE="--time=7-00:00:00" ;;
  ie350)     SLOTS=4;  SITE="--account=hallgatok --qos=hallgato_qos --partition=gpu --time=7-00:00:00" ;;
  alijagepe) SLOTS=4;  SITE="--time=UNLIMITED" ;;
  *) echo "unknown host ${HOST}" >&2; exit 1 ;;
esac
OUT="${ROOT}/fleet-scale"
BIN=${BIN:-./build-joint/llm_benchmark}
N=$(wc -l < "${PLAN}")
mkdir -p "${OUT}" logs
cp "${PLAN}" "${OUT}/tasks.txt"
# Same flags as tools/slurm/submit_unified.sh (shapes groups); joint tasks add
# --config joint_routing --teacher-episodes 10 in their task line.
export EXTRA_ARGS="--objective slo --episodes 40 --decision-credit --request-energy --gpu-features \
--hybrid-actions --meta --meta-episodes 400 --select-every 10 --validation-streams 8 --meta-forecast 10"
export STREAM_S=10
MAX_PARALLEL=${MAX_PARALLEL:-${SLOTS}}
# shellcheck disable=SC2086  # SITE is a list of flags
JOB=$(sbatch --parsable ${SITE} --mem="${MEM:-600M}" --job-name="fleet-scale" --array="0-$((N - 1))%${MAX_PARALLEL}" \
  --export=ALL,TASKS="${OUT}/tasks.txt",OUT="${OUT}",BIN="${BIN}",CONFIG=fixed_small_routing_heavy \
  tools/slurm/load_sweep.sbatch)
printf '{"job_id": "%s", "job_name": "fleet-scale", "config": "fixed_small_routing_heavy/joint_routing", "tasks": "%s", "max_parallel": %d, "stream_s": 10, "host": "%s", "submitted": "%s"}\n' \
  "${JOB}" "${OUT}/tasks.txt" "${MAX_PARALLEL}" "$(hostname)" "$(date -Iseconds)" > "${OUT}/job.json"
echo "Submitted batch job ${JOB} (${N} tasks on ${HOST}, at most ${MAX_PARALLEL} at once)"
