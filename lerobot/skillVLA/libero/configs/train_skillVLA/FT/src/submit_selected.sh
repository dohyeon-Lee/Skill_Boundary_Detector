#!/usr/bin/env bash
# One native Slurm job: selected raw data -> PCA/SBD/FSQ build -> three FT submissions.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../../src/submit_args.sh"
source "${SCRIPT_DIR}/../../../src/submit_job.sh"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../../../../.." && pwd)"
PYTHON="${PROJECT_ROOT}/.venv/bin/python"
: "${FT_SELECTED_BUNDLE:?Missing selected-episode preparation bundle}"
export SBD_GLOBAL_CONFIG="${FT_SELECTED_BUNDLE}/global_config.yaml"
mapfile -t RESOURCES < <("${PYTHON}" - "${FT_SELECTED_BUNDLE}/preparation.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))['build_settings']
for key in ['partition', 'qos', 'gres', 'cpus_per_task', 'mem', 'time', 'nodelist', 'exclude_nodes']:
    print(s[key])
PY
)
KIND="${FT_PREPARATION_KIND:-training}"
case "${KIND}" in
  training) JOB_NAME=FT_selected_data; BATCH=prepare_selected.sbatch ;;
  preview) JOB_NAME=LIBERO_SBD_preview; BATCH=prepare_preview.sbatch ;;
  combinations) JOB_NAME=LIBERO_SBD_combinations; BATCH=prepare_combinations.sbatch ;;
  *) echo "Unknown preparation kind: ${KIND}" >&2; exit 2 ;;
esac
ARGS=(--job-name="${JOB_NAME}" --partition="${RESOURCES[0]}" --qos="${RESOURCES[1]}"
      --gres="${RESOURCES[2]}" --cpus-per-task="${RESOURCES[3]}" --mem="${RESOURCES[4]}" --time="${RESOURCES[5]}"
      --output="${FT_SELECTED_BUNDLE}/prepare_%j.out" --error="${FT_SELECTED_BUNDLE}/prepare_%j.err")
[ -z "${RESOURCES[6]}" ] || ARGS+=(--nodelist="${RESOURCES[6]}")
[ -z "${RESOURCES[7]}" ] || ARGS+=(--exclude="${RESOURCES[7]}")
cd "${SCRIPT_DIR}/.."
submit_job "${ARGS[@]}" "${SCRIPT_DIR}/${BATCH}"
