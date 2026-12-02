#!/usr/bin/env bash
# Download/verify native training inputs from HF before submitting on this machine.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${ROOT}/.venv/bin/python"
[[ -x "${PYTHON}" ]] || PYTHON=python3
exec "${PYTHON}" "${ROOT}/tools/remote/hf_inputs.py" "$@"
