#!/usr/bin/env bash
#SBATCH --job-name=VSA_Term_retrofit
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
BOOTSTRAP_EXPORTS="$("${PROJECT_ROOT}/.venv/bin/python" "${SKILL_TERMINATOR_SRC}/config.py" --config "${SKILL_TERMINATOR_CONFIG}" --shell)"
eval "${BOOTSTRAP_EXPORTS}"
cd "${PROJECT_ROOT}"
source .venv/bin/activate
source lerobot/skillVLA/libero/configs/src/runtime_env.sh
export PYTHONPATH="${PROJECT_ROOT}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
ulimit -Sn "$(ulimit -Hn)"
source lerobot/skillVLA/libero/configs/src/gpu_guard.sh
require_cuda_or_requeue "${PROJECT_ROOT}/.venv/bin/python"
for phase in ${RETROFIT_PHASES}; do
  echo "Term-only phase: ${phase}; VSA remains frozen"
  python "${SKILL_TERMINATOR_SRC}/train.py" --config "${SKILL_TERMINATOR_CONFIG}" --phase "${phase}"
done
