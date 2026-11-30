#!/usr/bin/env bash
# SkillVLA remote dispatch
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then source "$(dirname "${BASH_SOURCE[0]}")/../../../../../remote.sh"; fi
# CPU-only Yonsei sbatch entry; reuse the existing child affinity/GPU isolation.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${SLURM_JOB_ID:?This entry requires a CPU Slurm allocation}"
exec bash "${HERE}/prepare_in_allocation.sh" "${SLURM_JOB_ID}" "$@"
