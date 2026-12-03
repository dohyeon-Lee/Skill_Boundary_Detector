#!/usr/bin/env bash
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then source "$(dirname "${BASH_SOURCE[0]}")/../../../../../remote.sh"; fi
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../src/submit.sh"
droid_ft_submit VSA "${NEWTASK_FT_VSA_CONFIG:-${HERE}/vsa_ft_config.yaml}" "$@"
