#!/usr/bin/env bash
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then source "$(dirname "${BASH_SOURCE[0]}")/../../../../../remote.sh"; fi
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../src/submit.sh"
droid_ft_submit Predictor "${SKILL_AUX_TRAIN_CONFIG:-${HERE}/predictor_ft_config.yaml}" "$@"
