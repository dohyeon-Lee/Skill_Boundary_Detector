#!/usr/bin/env bash
set -euo pipefail
exec bash "${PROJECT_ROOT:?}/lerobot/skillVLA/droid/configs/train_pi05/src/run_training.sh" "$1"
