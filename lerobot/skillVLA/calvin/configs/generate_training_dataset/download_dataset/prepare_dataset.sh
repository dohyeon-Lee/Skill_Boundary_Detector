#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(git -C "$HERE" rev-parse --show-toplevel)"
export PYTHONPATH="$PROJECT/lerobot/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$PROJECT/.venv/bin/python" "$HERE/src/launch_prepare_dataset.py" "$@"
