#!/usr/bin/env bash
# Submit original pi05, SkillVLA VSA and Predictor using one FT data selection.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"
PYTHON="${PROJECT_ROOT}/.venv/bin/python"
[ -x "${PYTHON}" ] || PYTHON=python3
exec "${PYTHON}" "${SCRIPT_DIR}/src/run_parallel.py" "$@"
