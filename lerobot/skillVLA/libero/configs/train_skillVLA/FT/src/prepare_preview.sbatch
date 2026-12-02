#!/usr/bin/env bash
#SBATCH --job-name=LIBERO_SBD_preview
#SBATCH --gres=gpu:1
set -euo pipefail
: "${FT_SELECTED_BUNDLE:?Missing preview preparation bundle}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "${SCRIPT_DIR}")}"
PROJECT_ROOT="$(cd "${FT_DIR}/../../../../../.." && pwd)"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec "${PROJECT_ROOT}/.venv/bin/python" -u "${FT_DIR}/src/preview_build.py" "${FT_SELECTED_BUNDLE}"
