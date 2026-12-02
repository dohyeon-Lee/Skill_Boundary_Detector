#!/usr/bin/env bash
#SBATCH --job-name=LIBERO_SBD_combinations
#SBATCH --gres=gpu:1
set -euo pipefail
: "${FT_SELECTED_BUNDLE:?Missing combinations bundle}"
FT_DIR="${SLURM_SUBMIT_DIR:?Missing FT submit directory}"
PROJECT_ROOT="$(cd "${FT_DIR}/../../../../../.." && pwd)"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec "${PROJECT_ROOT}/.venv/bin/python" -u "${FT_DIR}/src/combination_preview.py" "${FT_SELECTED_BUNDLE}"
