#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "${HERE}/../build_data/submit_build_all.sh" --config "${HERE}/newtask_ft_common_config.yaml" "$@"
