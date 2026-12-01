#!/usr/bin/env bash
# SkillVLA remote dispatch
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then source "$(dirname "${BASH_SOURCE[0]}")/../../../../remote.sh"; fi
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../src/submit.sh"
droid_pi05_submit "${TRAIN_PI05_CONFIG:-${HERE}/pi05_FT_config.yaml}" "$@"
