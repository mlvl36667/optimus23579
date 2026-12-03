#!/bin/bash
# Load sweep for the routing benchmarks (one array task = one load x one DQN
# training seed; every task also evaluates all heuristics). CONFIG selects the
# benchmark (default fixed_small_routing_heavy; joint_routing adds model choice).
# Site-specific options (partition, account, QOS, time limit) come from
# submit_load_sweep.sh. Each task logs PROGRESS lines that tools/slurm/sweep_eta.py turns into an ETA.
# Submit with tools/slurm/submit_load_sweep.sh, which writes the task table.
#SBATCH --job-name=load-sweep
#SBATCH --cpus-per-task=1
#SBATCH --mem=320M
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

TASKS=${TASKS:?TASKS (task table) must be set}
BIN=${BIN:-./build-cpu/llm_benchmark}
EXTRA_ARGS=${EXTRA_ARGS:-}
CONFIG=${CONFIG:-fixed_small_routing_heavy}
OUT=${OUT:?OUT (output directory) must be set}
STREAM_S=${STREAM_S:-10}
# Task line: RATE SEED [per-task benchmark flags, e.g. --min-quality 0.7]
read -r RATE SEED TASK_ARGS < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKS}")

# Keep each stream at STREAM_S seconds of arrivals (default 10 s, at least
# 150 requests) and train 150 episodes up to 50 requests/s, 50 longer above.
read -r IA N EP < <(python3 - "${RATE}" "${STREAM_S}" <<'PY'
import sys
r, s = float(sys.argv[1]), float(sys.argv[2])
print(repr(1.0 / r), max(150, int(round(s * r))), 150 if r <= 50 else 50)
PY
)
DIR="${OUT}/r${RATE}"
# Negative numbers become m<value> so that e.g. a shift of -5 and +5 get different directories.
[ -n "${TASK_ARGS:-}" ] && DIR="${DIR}_$(echo "${TASK_ARGS}" | sed 's/ -\([0-9]\)/ m\1/g' | tr -s -c 'A-Za-z0-9.' '_' | sed 's/^_*//; s/_*$//')"
mkdir -p "${DIR}"
echo "rate=${RATE} seed=${SEED} interarrival=${IA} prompts=${N} episodes=${EP} config=${CONFIG} bin=${BIN} extra=${EXTRA_ARGS} task_args=${TASK_ARGS:-} host=$(hostname)"
# shellcheck disable=SC2086  # EXTRA_ARGS is a list of flags
# Defaults first: the benchmark keeps the last value of a repeated flag, so
# EXTRA_ARGS and per-task flags (e.g. --beta-d 0.1, --episodes 150,
# --dqn-routing penalized) override them.
/usr/bin/time -f "elapsed %e s, maxrss %M KB" "${BIN}" \
  --config "${CONFIG}" --dqn-routing masked --mask-free-slot --beta-d 0.641 \
  --training-seed "${SEED}" --eval-streams 5 \
  --mean-interarrival "${IA}" --n-prompts "${N}" --episodes "${EP}" --outdir "${DIR}" \
  ${EXTRA_ARGS} ${TASK_ARGS:-}
