#!/usr/bin/env bash
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
set -euo pipefail
EVAL_DIR="${LIBERO_DP_EVAL_DIR:?}"
PROJECT_ROOT="$(cd "${EVAL_DIR}/../../../../../../.." && pwd)"
source "${PROJECT_ROOT}/.venv/bin/activate"
source "${EVAL_DIR}/../../../src/runtime_env.sh"
export PYTHONPATH="${PROJECT_ROOT}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
exec python -u "${EVAL_DIR}/src/slurm_pool.py" "${SBD_DP_POOL_STAGE:?}" \
  --work-dir "${SBD_DP_POOL_WORK:?}" --config "${LIBERO_DP_EVAL_CONFIG:?}"
