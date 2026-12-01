#!/usr/bin/env bash
# SkillVLA remote dispatch (direct execution only).
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  source "$(dirname "${BASH_SOURCE[0]}")/../../../../../remote.sh"
fi
# Submit Stage-1 evaluation; distribute task x panel work over a Slurm array.
set -euo pipefail
# Optional --JOB_ID reuses that Slurm allocation.
source "$(dirname "${BASH_SOURCE[0]}")/../../../src/submit_args.sh"

# Optional Slurm dependency, also forwarded by --yonsei. Keep it out of the
# persistent evaluation YAML so later launches do not inherit an old job ID.
EVAL_DEPENDENCY=""
for argument in "$@"; do
  [[ "${argument}" != -- ]] || break
  case "${argument}" in
    --dependency=*)
      [ -z "${EVAL_DEPENDENCY}" ] || { echo "Specify only one --dependency." >&2; exit 2; }
      EVAL_DEPENDENCY="${argument#--dependency=}"
      [[ "${EVAL_DEPENDENCY}" =~ ^(afterok|afterany):[1-9][0-9]*(:[1-9][0-9]*)*$ ]] || {
        echo "Use --dependency=afterok:JOB_ID or --dependency=afterany:JOB_ID." >&2
        exit 2
      }
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
CONFIG_PATH="${STAGE1_EVAL_CONFIG:-${SCRIPT_DIR}/pt_eval_config.yaml}"
CONFIG_RESOLVER="${STAGE1_EVAL_CONFIG_RESOLVER:-${SRC_DIR}/stage1_eval_config.py}"
# Logs and outputs/ live here. A wrapper (FT/eval) points it at its own folder while
# the engine (src/) stays in this directory.
export STAGE1_EVAL_WORK_DIR="${STAGE1_EVAL_WORK_DIR:-${SCRIPT_DIR}}"

PROJECT_ROOT_HINT="$(cd "${SCRIPT_DIR}/../../../../../../.." && pwd)"
select_bootstrap_python() {
  local candidate resolved
  for candidate in \
    "${STAGE1_EVAL_BOOTSTRAP_PYTHON:-}" \
    "${PROJECT_ROOT_HINT}/.venv/bin/python" \
    python3.12 python3.11 python3.10 python3 /usr/bin/python3; do
    [ -n "${candidate}" ] || continue
    if [[ "${candidate}" == */* ]]; then
      [ -x "${candidate}" ] || continue
      resolved="${candidate}"
    else
      resolved="$(command -v "${candidate}" 2>/dev/null || true)"
      [ -n "${resolved}" ] || continue
    fi
    if "${resolved}" -c \
      'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' \
      >/dev/null 2>&1; then
      printf '%s\n' "${resolved}"
      return 0
    fi
  done
  echo "Stage-1 eval requires Python >= 3.10; no compatible interpreter found." >&2
  return 1
}
BOOTSTRAP_PYTHON="$(select_bootstrap_python)"

# FT's wrapper sets CONFIG_PATH/WORK_DIR before entering this shared engine.
# On RunPod, prepare the inputs before the normal resolver checks local files.
# A ready snapshot re-enters this launcher once, with the HF hook bypassed.
if [ "${SBD_EVAL_HF_READY:-0}" != 1 ]; then
  HF_PREPARE_REQUESTED=0
  for arg in "$@"; do
    case "$arg" in --prepare-runpod|--download-only) HF_PREPARE_REQUESTED=1 ;; esac
  done
  EVAL_SERVER="$("${BOOTSTRAP_PYTHON}" \
    "${PROJECT_ROOT_HINT}/lerobot/skillVLA/libero/configs/src/global_config_loader.py" --key server)"
  if [ "${EVAL_SERVER}" = runpod ] || [ "${HF_PREPARE_REQUESTED}" = 1 ]; then
    HF_ARGS=("$@")
    [ "${STAGE1_EVAL_DRY_RUN:-0}" != 1 ] || HF_ARGS+=(--dry-run)
    exec "${BOOTSTRAP_PYTHON}" "${PROJECT_ROOT_HINT}/tools/runpod/prepare_eval.py" \
      --config "${CONFIG_PATH}" "${HF_ARGS[@]}"
  fi
fi

CONFIG_LIB="$(dirname "${CONFIG_PATH}")"
while [ ! -f "${CONFIG_LIB}/src/snapshot_config.sh" ]; do CONFIG_LIB="$(dirname "${CONFIG_LIB}")"; done
source "${CONFIG_LIB}/src/snapshot_config.sh"
export SBD_CONFIG_SNAPSHOT_ROOT="${STAGE1_EVAL_WORK_DIR}/support/.config_snapshots"
CONFIG_PATH="$(snapshot_config "${CONFIG_PATH}")"

STAGE1_EVAL_EXPORTS="$(
  "${BOOTSTRAP_PYTHON}" "${CONFIG_RESOLVER}" \
    --config "${CONFIG_PATH}" --shell
)"
eval "${STAGE1_EVAL_EXPORTS}"

# GR00T uses a separate environment that may have been installed before the
# shared SkillVLA dependencies. Check the real worker imports before reserving
# GPUs or packaging a broken environment into a node-local archive.
if [ "${EVAL_VENV_NAME:-.venv}" = .venv_groot_lerobot ]; then
  PYTHONPATH="${LEROBOT_ROOT}/src:${PROJECT_ROOT}/tools/lerobot-libero${PYTHONPATH:+:${PYTHONPATH}}" \
    HF_HUB_OFFLINE=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 MUJOCO_GL=egl \
    "${PROJECT_ROOT}/${EVAL_VENV_NAME}/bin/python" - "${SRC_DIR}/run_eval.py" <<'PY'
import runpy
import sys

entry = sys.argv[1]
sys.argv = [entry]
runpy.run_path(entry, run_name="stage1_eval_runtime_check")
from lerobot.policies.skill_groot.native import native_modules
native_modules()
print("Stage-1 GR00T evaluation runtime imports OK", flush=True)
PY
fi

source "${CONFIG_LIB}/src/submit_job.sh"
EVAL_SLURM_SUBMIT_MODE="$(submit_job_slurm_mode)"
case "${EVAL_SLURM_SUBMIT_MODE}" in
  sbatch|srun|srun_existing) ;;
  *) echo "Unknown slurm_submit_mode: ${EVAL_SLURM_SUBMIT_MODE}" >&2; exit 2 ;;
esac
if [ -n "${EVAL_DEPENDENCY}" ] && {
  [ "${EVAL_SLURM_SUBMIT_MODE}" != sbatch ] ||
  [ "$(submit_job_scheduler)" != slurm ] || [ -n "${SLURM_JOB_ID:-}" ];
}; then
  echo "--dependency requires a new Slurm sbatch evaluation." >&2
  exit 2
fi
PLANNED_GPUS="${EVAL_NUM_GPUS}"
[ -z "${SLURM_JOB_ID:-}" ] || PLANNED_GPUS=1
if [ "${EVAL_SLURM_SUBMIT_MODE}" != sbatch ]; then PLANNED_GPUS=1; fi
PACKING_EXPORTS="$(
  "${BOOTSTRAP_PYTHON}" "${CONFIG_LIB}/src/eval_gpu_packing.py" \
    --items-json "${TASK_IDS}" \
    --panel-count "${PANEL_COUNT}" \
    --gpus "${PLANNED_GPUS}" \
    --max-workers-per-gpu "${EVAL_MAX_WORKERS_PER_GPU}" \
    --shell
)"
eval "${PACKING_EXPORTS}"

source "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/src/node_local_venv.sh"
if [ "$(submit_job_scheduler)" = local ]; then
  EVAL_NODE_LOCAL_VENV="${EVAL_NODE_LOCAL_VENV:-0}"
fi
EVAL_VENV_ARCHIVE=""
if [ "${EVAL_NODE_LOCAL_VENV:-1}" = "1" ]; then
  if ! EVAL_VENV_ARCHIVE="$(prepare_node_local_venv_archive \
    "${PROJECT_ROOT}" "Stage-1 eval venv" "${PROJECT_ROOT}/${EVAL_VENV_NAME:-.venv}")"; then
    EVAL_VENV_ARCHIVE=""
    echo "Stage-1 eval: venv archive unavailable; using shared venv." >&2
  fi
fi
export EVAL_VENV_ARCHIVE

for artifact in "${POLICY_PATH}" "${FSQ_PATH}" "${SKILL_DATASET_DIR}"; do
  [ -e "${artifact}" ] || { echo "Missing artifact: ${artifact}" >&2; exit 1; }
done

SBATCH_ARGS=(
  --job-name="${STAGE1_EVAL_JOB_NAME:-S1eval}"
  --partition="${EVAL_PARTITION}"
  --qos="${EVAL_QOS}"
  --gres="${EVAL_GRES}"
  --cpus-per-task="${EVAL_CPUS_PER_TASK}"
  --mem="${EVAL_MEM}"
  --time="${EVAL_TIME}"
)
[ -z "${EVAL_NODELIST}" ] || SBATCH_ARGS+=(--nodelist="${EVAL_NODELIST}")
[ -z "${EVAL_EXCLUDE_NODES}" ] || SBATCH_ARGS+=(--exclude="${EVAL_EXCLUDE_NODES}")
[ -z "${EVAL_DEPENDENCY}" ] || SBATCH_ARGS+=(--dependency="${EVAL_DEPENDENCY}")

cd "${STAGE1_EVAL_WORK_DIR}"
mkdir -p support/logs
echo "Submit Stage-1 eval"
echo "  models : ${MODEL_ARCHITECTURES}"
echo "  tasks  : ${TARGET_TASK} dataset=${DATASET_TASK_IDS} env=${TASK_IDS}"
echo "  work   : ${EVAL_EXPECTED_TASKS} tasks x ${PANEL_COUNT} panels"
echo "  output : ${EVAL_OUT_DIR}"
echo "  GPUs   : ${EVAL_PHYSICAL_GPU_COUNT} physical (requested ${EVAL_NUM_GPUS})"
echo "  workers: ${EVAL_LOGICAL_WORKER_COUNT} total, max ${EVAL_MAX_WORKERS_PER_GPU}/GPU"
echo "  load   : max ${EVAL_MAX_UNITS_PER_GPU} task/panel pairs per GPU"
echo "  config Python: ${BOOTSTRAP_PYTHON}"
[ -z "${EVAL_DEPENDENCY}" ] || echo "  dependency: ${EVAL_DEPENDENCY}"

if [ "${STAGE1_EVAL_DRY_RUN:-0}" = 1 ]; then
  echo "Dry run: nothing submitted."
  exit 0
fi

# Bash reads a running file incrementally. Keep git pulls/edits from moving its
# read offsets while it waits for workers in a persistent allocation.
EVAL_EXEC_SCRIPT="$(mktemp "$(dirname "${CONFIG_PATH}")/eval.runtime.XXXXXX")"
cp -- "${SRC_DIR}/eval.sbatch" "${EVAL_EXEC_SCRIPT}"
bash -n "${EVAL_EXEC_SCRIPT}"

if [ "${EVAL_SLURM_SUBMIT_MODE}" = srun_existing ] || \
   { [ "${EVAL_SLURM_SUBMIT_MODE}" = srun ] && [ -z "${SLURM_JOB_ID:-}" ]; }; then
  echo "  mode   : ${EVAL_SLURM_SUBMIT_MODE}; one GPU with concurrent evaluation workers"
  STAGE1_EVAL_DIR="${SCRIPT_DIR}" STAGE1_EVAL_CONFIG="${CONFIG_PATH}" \
    SBD_SLURM_SUBMIT_MODE="${EVAL_SLURM_SUBMIT_MODE}" \
    submit_job "${SBATCH_ARGS[@]}" "${EVAL_EXEC_SCRIPT}"
elif [ "${SBD_SRUN_SESSION:-0}" = "1" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
  echo "  mode   : direct evaluation in allocated shell ${SLURM_JOB_ID}"
  STAGE1_EVAL_DIR="${SCRIPT_DIR}" STAGE1_EVAL_CONFIG="${CONFIG_PATH}" \
    bash "${EVAL_EXEC_SCRIPT}"
elif [ -n "${SLURM_JOB_ID:-}" ]; then
  echo "  mode   : direct evaluation in allocation ${SLURM_JOB_ID}"
  STAGE1_EVAL_DIR="${SCRIPT_DIR}" STAGE1_EVAL_CONFIG="${CONFIG_PATH}" \
    SBD_SRUN_SESSION=1 \
    bash "${EVAL_EXEC_SCRIPT}"
elif [ "${EVAL_PHYSICAL_GPU_COUNT}" -le 1 ]; then
  echo "  mode   : one sbatch job"
  STAGE1_EVAL_DIR="${SCRIPT_DIR}" STAGE1_EVAL_CONFIG="${CONFIG_PATH}" \
    bash "${_SUBMIT_JOB_SRC}/submit_job.sh" batch "${SBATCH_ARGS[@]}" "${EVAL_EXEC_SCRIPT}"
else
  # A retry may target only failed physical GPU groups while retaining the
  # original packing plan, e.g. STAGE1_EVAL_ARRAY_SPEC=4,5.
  ARRAY_SPEC="${STAGE1_EVAL_ARRAY_SPEC:-0-$((EVAL_PHYSICAL_GPU_COUNT - 1))%${EVAL_PHYSICAL_GPU_COUNT}}"
  echo "  mode   : array ${ARRAY_SPEC}"
  STAGE1_EVAL_DIR="${SCRIPT_DIR}" STAGE1_EVAL_CONFIG="${CONFIG_PATH}" \
    bash "${_SUBMIT_JOB_SRC}/submit_job.sh" batch --array="${ARRAY_SPEC}" \
      --output=support/logs/%x_%A_%a.out --error=support/logs/%x_%A_%a.err \
      "${SBATCH_ARGS[@]}" "${EVAL_EXEC_SCRIPT}"
fi
