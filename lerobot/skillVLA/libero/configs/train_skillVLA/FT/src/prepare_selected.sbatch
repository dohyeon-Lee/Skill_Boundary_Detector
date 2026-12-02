#!/usr/bin/env bash
#SBATCH --job-name=FT_selected_data
#SBATCH --gres=gpu:1
set -euo pipefail
: "${FT_SELECTED_BUNDLE:?Missing selected-episode preparation bundle}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Slurm spools this file; SUBMIT_DIR remains the checked-out FT directory.
FT_DIR="${SLURM_SUBMIT_DIR:-$(dirname "${SCRIPT_DIR}")}"
PROJECT_ROOT="$(cd "${FT_DIR}/../../../../../.." && pwd)"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec "${PROJECT_ROOT}/.venv/bin/python" -u "${FT_DIR}/src/selected_ft_data.py" "${FT_SELECTED_BUNDLE}"
