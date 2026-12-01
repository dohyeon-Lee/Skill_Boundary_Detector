#!/usr/bin/env bash
# SkillVLA remote dispatch is handled by PT/FT submit_train.sh.
set -euo pipefail
ulimit -n "$(ulimit -Hn)"
: "${PROJECT_ROOT:?Submit with the DROID pi05 launcher}"
export SBD_GLOBAL_CONFIG="$(dirname "$1")/global_config.yaml"
export PYTHONPATH="${PROJECT_ROOT}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SBD_GPU_GUARD_TERMINAL_ON_OOM=1
source "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/src/runtime_env.sh"
cd "$PROJECT_ROOT"
exec "${PROJECT_ROOT}/.venv/bin/python" "${PROJECT_ROOT}/lerobot/skillVLA/droid/configs/train_pi05/PT/src/train_pi05_config.py" --config "$1" --run
