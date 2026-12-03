#!/usr/bin/env bash
# Submit enabled native pi05/VSA/Predictor FT recipes with one frozen selection.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../../../../../.." && pwd)"
export PYTHONPATH="${ROOT}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${ROOT}/.venv/bin/python" "${HERE}/src/run_parallel.py" "$@"
