#!/bin/bash
# Re-runs earlier SLO sweeps with checkpoint selection and switch tuning on
# eight validation streams, so that every result uses the same selection.
# Flags are those of the original runs plus --validation-streams 8.
#
# Usage: tools/slurm/submit_unified.sh GROUP [OUTROOT]
#   meta-fixed    base schedule, fixed model: meta with/without 10 s forecast,
#                 with/without four-fold bursts (DQN 40 episodes)
#   meta-joint    the same on joint routing (DQN with 10 teacher episodes)
#   shapes-fixed  five load shapes, fixed model, meta with 10 s forecast
#   shapes-joint  the same on joint routing
#   wake, penalty-fixed, noise
#                 the sensitivity groups of submit_meta_sensitivity.sh
# Results go to OUTROOT/v8-GROUP (default OUTROOT: benchmarks).
# Environment: SEEDS (default "42 43 44 45 46"), MAX_PARALLEL, BIN.
set -euo pipefail
GROUP=${1:?usage: submit_unified.sh GROUP [OUTROOT]}
ROOT=${2:-benchmarks}
V=8
case "${GROUP}" in
  wake|penalty-fixed|noise)
    VALIDATION_STREAMS=${V} SUFFIX=-v8 exec bash tools/slurm/submit_meta_sensitivity.sh "${GROUP}" "${ROOT}" ;;
esac

BASE="--objective slo --episodes 40 --decision-credit --request-energy --gpu-features --hybrid-actions \
--meta --meta-episodes 400 --select-every 10 --validation-streams ${V}"
SCHEDULE="--rate-schedule 12.5:30,50:30,100:20,25:30,200:10 --n-prompts 6600"
SHAPES="--rate-schedule 10:15,30:15,60:15,100:15,150:15,200:15,100:15,30:15 --n-prompts 10200;\
--rate-schedule 20:55,300:5 --n-prompts 5200;\
--rate-schedule 10:20,25:20,50:20,90:20,50:20,25:20 --n-prompts 5000;\
--rate-schedule 15:60,150:60 --n-prompts 9900;\
--rate-schedule 5:40,15:40,30:40 --n-prompts 4000"
# The base-schedule runs vary the forecast; --meta-period 2 is the default
# period and only marks the run without forecast.
META_VARIANTS="--meta-forecast 10;--meta-period 2;--bursts 4 0.1 2 --meta-forecast 10;--bursts 4 0.1 2 --meta-period 2"

case "${GROUP}" in
  meta-fixed)   CONFIG=fixed_small_routing_heavy; EXTRA="${BASE} ${SCHEDULE}"; VARIANTS="${META_VARIANTS}" ;;
  meta-joint)   CONFIG=joint_routing; EXTRA="${BASE} ${SCHEDULE} --teacher-episodes 10"; VARIANTS="${META_VARIANTS}" ;;
  shapes-fixed) CONFIG=fixed_small_routing_heavy; EXTRA="${BASE} --meta-forecast 10"; VARIANTS="${SHAPES}" ;;
  shapes-joint) CONFIG=joint_routing; EXTRA="${BASE} --meta-forecast 10 --teacher-episodes 10"; VARIANTS="${SHAPES}" ;;
  *) echo "unknown group ${GROUP}" >&2; exit 1 ;;
esac
export CONFIG EXTRA_ARGS="${EXTRA}" VARIANTS SEEDS="${SEEDS:-42 43 44 45 46}" JOB_NAME="v8-${GROUP}"
export BIN="${BIN:-./build-joint/llm_benchmark}"
exec bash tools/slurm/submit_load_sweep.sh "${ROOT}/v8-${GROUP}" 55
