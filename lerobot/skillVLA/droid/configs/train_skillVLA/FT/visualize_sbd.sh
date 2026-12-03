#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "${HERE}/../../../../../.." && pwd)"
export PYTHONPATH="${PROJECT}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="${PROJECT}/.cache/matplotlib"
exec "${PROJECT}/.venv/bin/python" -u "${HERE}/src/visualize_sbd.py" "$@"
