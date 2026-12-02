#!/bin/bash
# Usage: [BIN=...] [CONFIG=...] [EXTRA_ARGS="..."] [JOB_NAME=...] [MAX_PARALLEL=N] [SITE_ARGS="..."]
#        tools/slurm/submit_load_sweep.sh OUTDIR [RATE ...]
# Writes OUTDIR/tasks.txt (heaviest loads first), submits one array job,
# records it in OUTDIR/job.json and prints a first ETA (tools/slurm/sweep_eta.py).
# BIN defaults to ./build-cpu/llm_benchmark; EXTRA_ARGS adds benchmark flags,
# e.g. EXTRA_ARGS=--hybrid-actions BIN=./build-hybrid/llm_benchmark.
# MAX_PARALLEL caps concurrently running tasks (SLURM array throttle).
# VARIANTS="flags A;flags B" runs every rate x seed once per flag set (each
# variant gets its own result directory); STREAM_S sets the stream length;
# SEEDS="42 43 44" (default) lists the DQN training seeds.
# SITE_ARGS defaults per cluster: the ie350-gpu "gpu" partition needs the
# student account/QOS; elsewhere (e.g. ethnode, 6 h limit) the default partition.
set -euo pipefail
OUT=${1:?usage: submit_load_sweep.sh OUTDIR [RATE ...]}; shift
RATES=("$@")
[ ${#RATES[@]} -gt 0 ] || RATES=(2000 1500 1200 1000 800 700 600 500 400 300 200 100 50 25 12.5)
mkdir -p "${OUT}" logs
: > "${OUT}/tasks.txt"
IFS=';' read -r -a VARS <<< "${VARIANTS:-}"
[ ${#VARS[@]} -gt 0 ] || VARS=("")
read -r -a SEED_LIST <<< "${SEEDS:-42 43 44}"
for r in "${RATES[@]}"; do for v in "${VARS[@]}"; do for s in "${SEED_LIST[@]}"; do
  echo "${r} ${s} ${v}" | sed 's/ *$//' >> "${OUT}/tasks.txt"
done; done; done
N=$(wc -l < "${OUT}/tasks.txt")
BIN=${BIN:-./build-cpu/llm_benchmark}
CONFIG=${CONFIG:-fixed_small_routing_heavy}
NAME=${JOB_NAME:-load-sweep}
MAX_PARALLEL=${MAX_PARALLEL:-0}
if [ -z "${SITE_ARGS+x}" ]; then
  if sinfo -h -p gpu -o %P 2>/dev/null | grep -q gpu; then
    SITE_ARGS="--account=hallgatok --qos=hallgato_qos --partition=gpu --time=12:00:00"
  else
    SITE_ARGS="--time=06:00:00"
  fi
fi
[ -x "${BIN}" ] || { echo "missing benchmark binary ${BIN}" >&2; exit 1; }
ARRAY="0-$((N - 1))"
[ "${MAX_PARALLEL}" -gt 0 ] && ARRAY="${ARRAY}%${MAX_PARALLEL}"
# shellcheck disable=SC2086  # SITE_ARGS is a list of flags
# EXTRA_ARGS travels through the environment (--export=ALL): sbatch splits the
# --export list at commas, which would cut e.g. --rate-schedule 25:20,100:10.
export EXTRA_ARGS="${EXTRA_ARGS:-}" STREAM_S="${STREAM_S:-10}"
JOB=$(sbatch --parsable ${SITE_ARGS} --job-name="${NAME}" --array="${ARRAY}" \
  --export=ALL,TASKS="${OUT}/tasks.txt",OUT="${OUT}",BIN="${BIN}",CONFIG="${CONFIG}" \
  tools/slurm/load_sweep.sbatch)
printf '{"job_id": "%s", "job_name": "%s", "config": "%s", "tasks": "%s", "max_parallel": %d, "stream_s": %s, "host": "%s", "submitted": "%s"}\n' \
  "${JOB}" "${NAME}" "${CONFIG}" "${OUT}/tasks.txt" "${MAX_PARALLEL}" "${STREAM_S:-10}" "$(hostname)" "$(date -Iseconds)" > "${OUT}/job.json"
echo "Submitted batch job ${JOB} (${N} tasks, config ${CONFIG}, ${SITE_ARGS})"
echo "ETA later: python3 tools/slurm/sweep_eta.py ${OUT}"
sleep 5
python3 tools/slurm/sweep_eta.py "${OUT}" || true
