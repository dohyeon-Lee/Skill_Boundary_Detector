#!/usr/bin/env bash
# SkillVLA remote dispatch (direct execution only).
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  source "$(dirname "${BASH_SOURCE[0]}")/../../../../../remote.sh"
fi
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARED="${SCRIPT_DIR}/../../../src"
source "${SHARED}/submit_args.sh"
if [ "$#" -ne 0 ]; then
  echo "Usage: $0 [--JOB_ID] [--yonsei]" >&2
  exit 2
fi
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../../../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
source "${SHARED}/snapshot_config.sh"
source "${SHARED}/submit_job.sh"
CONFIG_PATH="$(snapshot_config "${SKILL_TERMINATOR_CONFIG:-${SCRIPT_DIR}/terminator_ft_config.yaml}")"
BOOTSTRAP_EXPORTS="$("${PROJECT_ROOT}/.venv/bin/python" "${SCRIPT_DIR}/src/config.py" --config "${CONFIG_PATH}" --shell)"
eval "${BOOTSTRAP_EXPORTS}"
echo "Frozen-VSA Term retrofit: ${RETROFIT_PHASES}"
echo "VSA   : ${VSA_CHECKPOINT_PATH}"
echo "Output: ${RETROFIT_OUTPUT}"
ARGS=(--job-name=VSA_Term_retrofit --partition="${TRAIN_PARTITION}" --qos="${TRAIN_QOS}"
      --gres="${TRAIN_GRES}" --cpus-per-task="${TRAIN_CPUS_PER_TASK}"
      --mem="${TRAIN_MEM}" --time="${TRAIN_TIME}")
[ -z "${TRAIN_NODELIST}" ] || ARGS+=(--nodelist="${TRAIN_NODELIST}")
[ -z "${TRAIN_EXCLUDE_NODES}" ] || ARGS+=(--exclude="${TRAIN_EXCLUDE_NODES}")
if [ "${SKILL_TERMINATOR_DRY_RUN:-0}" = 1 ]; then
  echo "Dry run: ${ARGS[*]}"
  exit 0
fi
cp "${SCRIPT_DIR}/src/train.sbatch" "$(dirname "${CONFIG_PATH}")/train.sbatch"
cd "${SCRIPT_DIR}"
mkdir -p logs
SKILL_TERMINATOR_CONFIG="${CONFIG_PATH}" \
SKILL_TERMINATOR_SRC="${SCRIPT_DIR}/src" \
  submit_job "${ARGS[@]}" "$(dirname "${CONFIG_PATH}")/train.sbatch"
