#!/usr/bin/env bash
# Preview random episode combinations; prepare missing labels on the selected GPU.
# SkillVLA remote dispatch (direct execution only).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../../../../remote.sh"
source "${HERE}/../../src/submit_args.sh"
PROJECT_ROOT="$(cd "${HERE}/../../../../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
# The launcher renders on CPU; do not erase an allocation's GPU visibility
# before the optional build job receives its environment.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export MPLCONFIGDIR="${PROJECT_ROOT}/.cache/matplotlib"
exec "${PROJECT_ROOT}/.venv/bin/python" -u "${HERE}/src/visualize_sbd.py" "$@"
