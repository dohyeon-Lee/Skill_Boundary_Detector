#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../../src/submit_stage.sh"
calvin_submit_stage FSQ "$HERE/fsq_config.yaml" "$@"
