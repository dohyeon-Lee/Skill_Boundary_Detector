#!/usr/bin/env bash
# Stage-1 VSA/Cond-Gemma multi-model closed-loop evaluation.
#SBATCH --job-name=S1eval
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=support/logs/%x_%j.out
#SBATCH --error=support/logs/%x_%j.err
set -euo pipefail

SUBMIT_DIR="${STAGE1_EVAL_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SRC_DIR="${SUBMIT_DIR}/src"
CONFIG_PATH="${STAGE1_EVAL_CONFIG:-${SUBMIT_DIR}/pt_eval_config.yaml}"
CONFIG_RESOLVER="${STAGE1_EVAL_CONFIG_RESOLVER:-${SRC_DIR}/stage1_eval_config.py}"
PROJECT_ROOT_HINT="$(cd "${SUBMIT_DIR}/../../../../../../.." && pwd)"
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

if [[ "${SBD_GPU_MEMORY_GUARD:-false}" == @(1|true|True) ]] && \
   [ "${SBD_GPU_GUARD_CHILD:-0}" != 1 ]; then
  exec "${BOOTSTRAP_PYTHON}" \
    "${PROJECT_ROOT_HINT}/lerobot/skillVLA/libero/configs/src/guard_eval.py" "$0" "$@"
fi

# submit_eval.sh exports one frozen resolution.  Resolve here only for direct
# `sbatch src/eval.sbatch` use; this keeps array elements on the same output path.
if [ -z "${POLICY_PATH:-}" ]; then
  STAGE1_EVAL_EXPORTS="$(
    "${BOOTSTRAP_PYTHON}" "${CONFIG_RESOLVER}" \
      --config "${CONFIG_PATH}" --shell
  )"
  eval "${STAGE1_EVAL_EXPORTS}"
fi

if [ -z "${EVAL_GPU_GROUPS_JSON:-}" ]; then
  PACKING_EXPORTS="$(
    "${BOOTSTRAP_PYTHON}" "${SUBMIT_DIR}/../../../src/eval_gpu_packing.py" \
      --items-json "${TASK_IDS}" \
      --panel-count "${PANEL_COUNT}" \
      --gpus 1 \
      --max-workers-per-gpu "${EVAL_MAX_WORKERS_PER_GPU}" \
      --shell
  )"
  eval "${PACKING_EXPORTS}"
fi

cd "${LEROBOT_ROOT}"
SHARED_VENV="$(readlink -f "${PROJECT_ROOT}/${EVAL_VENV_NAME:-.venv}")"
EVAL_VENV="${SHARED_VENV}"
source "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/src/node_local_venv.sh"
if [ -n "${EVAL_VENV_ARCHIVE:-}" ]; then
  if STAGED_VENV="$(stage_node_local_venv \
    "${EVAL_VENV_ARCHIVE}" "${SHARED_VENV}" "Stage-1 eval venv")"; then
    EVAL_VENV="${STAGED_VENV}"
  fi
fi
EVAL_PYTHON="${EVAL_VENV}/bin/python"
export VIRTUAL_ENV="${EVAL_VENV}"
export PATH="${EVAL_VENV}/bin:${PATH}"
source "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/src/runtime_env.sh"
unset LD_LIBRARY_PATH

# Robosuite 1.4 otherwise opens a fixed /tmp/robosuite.log during import. On
# shared nodes that file can belong to another user. Use its supported private
# macros hook to disable that redundant file log; Slurm still captures stderr.
"${EVAL_PYTHON}" - <<'PY'
import fcntl
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("robosuite")
if spec is not None and spec.origin:
    package = Path(spec.origin).parent
    with (package / ".sbd_macros.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        private = package / "macros_private.py"
        if not private.exists():
            private.write_text("from . import macros\nmacros.FILE_LOGGING_LEVEL = None\n")
PY

# Coffee's pinned simulator runs in its own interpreter; it has no LIBERO assets.
LIBERO_REPO_ROOT=""
if [ "${STAGE1_EVAL_ENV_TYPE:-libero}" = libero ]; then
LIBERO_REPO_ROOT="${PROJECT_ROOT}/tools/lerobot-libero"
LIBERO_SOURCE_ROOT="${LIBERO_REPO_ROOT}/libero"
LIBERO_BENCHMARK_ROOT="${LIBERO_SOURCE_ROOT}/libero"
# Every task gets its own config dir. Sharing one file across array tasks
# (and across concurrent libero jobs) let a task read a config another job
# was mid-rewrite, resolving bddl_files to a stale root and killing the run.
LIBERO_CONFIG_TMP_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
LIBERO_LOCAL_CONFIG_DIR="$(mktemp -d "${LIBERO_CONFIG_TMP_ROOT}/libero_cfg.XXXXXX")"
if [ ! -d "${LIBERO_BENCHMARK_ROOT}/init_files" ]; then
  echo "LIBERO init_files not found: ${LIBERO_BENCHMARK_ROOT}/init_files" >&2
  exit 1
fi
mkdir -p "${LIBERO_LOCAL_CONFIG_DIR}" support/logs "${STAGE1_EVAL_WORK_DIR:-${SUBMIT_DIR}}/support/logs"
cat > "${LIBERO_LOCAL_CONFIG_DIR}/config.yaml" <<EOF
benchmark_root: ${LIBERO_BENCHMARK_ROOT}
bddl_files: ${LIBERO_BENCHMARK_ROOT}/bddl_files
init_states: ${LIBERO_BENCHMARK_ROOT}/init_files
datasets: ${LIBERO_SOURCE_ROOT}/datasets
assets: ${LIBERO_BENCHMARK_ROOT}/assets
EOF
export LIBERO_CONFIG_PATH="${LIBERO_LOCAL_CONFIG_DIR}"

else
  mkdir -p support/logs "${STAGE1_EVAL_WORK_DIR:-${SUBMIT_DIR}}/support/logs"
fi

for artifact in "${POLICY_PATH}" "${SKILL_DATASET_DIR}" "${DINO_MODEL_PATH}"; do
  if [ ! -e "${artifact}" ]; then
    echo "Missing Stage-1 eval artifact: ${artifact}" >&2
    exit 1
  fi
done
if [ -n "${EVAL_INIT_STATES_PATH}" ] && [ ! -f "${EVAL_INIT_STATES_PATH}" ]; then
  echo "Missing episode-exact init states: ${EVAL_INIT_STATES_PATH}" >&2
  exit 1
fi
mkdir -p "${EVAL_OUT_DIR}"

SKILL_HTML_EFFECTIVE="${SKILL_HTML}"
if [ "${SKILL_HTML}" = true ] && [ ! -f "${SKILL_LATENTS_PATH}" ]; then
  echo "[warn] ${SKILL_LATENTS_PATH} missing; disabling skill HTML."
  SKILL_HTML_EFFECTIVE=false
fi

WANDB_ARGS=()
if [ "${WANDB_ENABLE}" = true ]; then
  WANDB_ARGS+=(--wandb_project="${WANDB_PROJECT}")
fi

echo "START STAGE-1 EVAL"
echo "node     : ${SLURMD_NODENAME:-${HOSTNAME:-unknown}}"
echo "job      : ${SLURM_JOB_ID:-none} array=${SLURM_ARRAY_TASK_ID:-none}"
echo "cuda     : ${CUDA_VISIBLE_DEVICES:-unset}"
echo "venv     : ${EVAL_VENV}"
echo "grid     : ${MODEL_COUNT} models x ${CHECKPOINT_COUNT} checkpoints = ${PANEL_COUNT} panels"
echo "video    : ${GRID_COLUMNS} columns (rows automatic)"
echo "models   : ${MODEL_ARCHITECTURES}"
echo "contract : auto-detected independently from every checkpoint"
echo "skills   : ${SKILL_DATASET_DIR}"
echo "term     : primary=${TERMINATOR_VARIANT} (used by advance_mode=external|own|original)"
echo "replan   : n_action_steps=${N_ACTION_STEPS} immediate_on_skill_end=${IMMEDIATE_REPLAN_ON_SKILL_END} min_skill_steps=${MIN_SKILL_STEPS} reject_same_skill=${REJECT_SAME_SKILL_TRANSITION}"
echo "suite    : ${TARGET_TASK} dataset_task_ids=${DATASET_TASK_IDS} env_task_ids=${TASK_IDS} episodes=${N_EPISODES}"
echo "output   : ${EVAL_OUT_DIR}"
nvidia-smi || true

# One Slurm array element owns one physical GPU and runs its assigned logical
# task/panel workers concurrently on that CUDA device. Keep the full panel list
# in MODELS_JSON for stable result directories, ordering and comparison videos.
GPU_GROUP_INDEX="${SLURM_ARRAY_TASK_ID:-0}"
mapfile -t LOCAL_WORKER_ROWS < <(
  "${BOOTSTRAP_PYTHON}" - "${EVAL_GPU_GROUPS_JSON}" "${GPU_GROUP_INDEX}" <<'PY'
import json, sys
groups = json.loads(sys.argv[1])
index = int(sys.argv[2])
if not 0 <= index < len(groups):
    raise SystemExit(f"GPU group {index} outside [0, {len(groups)})")
for worker in groups[index]:
    print(
        str(int(worker["worker_index"]))
        + "\t" + json.dumps(worker["items"], separators=(",", ":"))
        + "\t" + str(worker["tag"])
        + "\t" + ",".join(str(int(panel)) for panel in worker.get("panels", []))
    )
PY
)
if [ "${#LOCAL_WORKER_ROWS[@]}" -eq 0 ]; then
  echo "No logical workers assigned to GPU group ${GPU_GROUP_INDEX}." >&2
  exit 1
fi
LOCAL_WORKER_COUNT="${#LOCAL_WORKER_ROWS[@]}"
LOCAL_CPU_THREADS=$((EVAL_CPUS_PER_TASK / LOCAL_WORKER_COUNT))
(( LOCAL_CPU_THREADS > 0 )) || LOCAL_CPU_THREADS=1
echo "workers  : ${LOCAL_WORKER_COUNT} local / ${EVAL_LOGICAL_WORKER_COUNT} total"
echo "CPU split: ${LOCAL_CPU_THREADS} threads x ${LOCAL_WORKER_COUNT} workers"

source "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/src/gpu_guard.sh"
source "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/src/stall_guard.sh"

# Each physical GPU group has its own node-local lock, on Slurm and RunPod.
# Lock only model construction in Python, never the worker's whole evaluation.
EVAL_MODEL_LOAD_LOCK=""
if (( LOCAL_WORKER_COUNT > 1 )); then
  EVAL_MODEL_LOAD_LOCK="$(mktemp "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/s1eval_model_load.XXXXXX")"
  export LEROBOT_MODEL_LOAD_LOCK="${EVAL_MODEL_LOAD_LOCK}"
  echo "Model loading: one worker at a time per GPU; evaluations remain concurrent"
fi

WORKER_PIDS=()
WORKER_LABELS=()
WORKER_MARKERS=()
WORKER_CUDA_MARKERS=()
WORKER_ERR_LOGS=()
EVAL_EXECUTION_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-${SBD_LOCAL_JOB_ID:-local}}}"
EVAL_MARKER_ID="${SLURM_JOB_ID:-$$}"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SBD_TRAINING_PARENT_ID:-}" ]; then
  # Separate attempts inside one held allocation must never overwrite worker logs.
  EVAL_EXECUTION_ID="${EVAL_EXECUTION_ID}_${SBD_TRAINING_PARENT_ID}"
fi
if [ "${SBD_SRUN_EXISTING_STEP:-0}" = "1" ]; then
  EVAL_EXECUTION_ID="${EVAL_EXECUTION_ID}_step${SLURM_STEP_ID:?Missing srun step ID}"
  EVAL_MARKER_ID="${EVAL_MARKER_ID}_step${SLURM_STEP_ID}"
fi
export SBD_EVAL_EPISODE_PROGRESS=1
if [ -n "${SBD_LOCAL_JOB_ID:-${SLURM_JOB_ID:-}}" ]; then
  STAGE1_EVAL_WORK_DIR="${STAGE1_EVAL_WORK_DIR:-${SUBMIT_DIR}}" \
    "${BOOTSTRAP_PYTHON}" "${PROJECT_ROOT}/lerobot/src/lerobot/utils/eval_progress.py" "${EVAL_EXECUTION_ID}"
fi
for row in "${LOCAL_WORKER_ROWS[@]}"; do
  IFS=$'\t' read -r worker_index worker_task_ids worker_tag worker_panel_indices <<< "${row}"
  log_prefix="${STAGE1_EVAL_WORK_DIR:-${SUBMIT_DIR}}/support/logs/${EVAL_EXECUTION_ID}_${GPU_GROUP_INDEX}_${worker_tag}"
  ready_marker="${SLURM_TMPDIR:-/tmp}/s1eval_${EVAL_MARKER_ID}_${worker_tag}.ready"
  cuda_marker="${SLURM_TMPDIR:-/tmp}/s1eval_${EVAL_MARKER_ID}_${worker_tag}.cuda_failed"
  rm -f "${ready_marker}" "${cuda_marker}"
  echo "launching ${worker_tag} tasks=${worker_task_ids} panels=${worker_panel_indices:-all}; logs=${log_prefix}.{out,err}"
  (
    export TASK_IDS="${worker_task_ids}"
    export TASK_TAG="${worker_tag}"
    # Empty only for legacy task-only plans inherited from an older submitter.
    export PANEL_INDICES="${worker_panel_indices}"
    export LEROBOT_STARTUP_READY_MARKER="${ready_marker}"
    export LEROBOT_CUDA_GUARD_FAILURE_MARKER="${cuda_marker}"
    if [ "${LEROBOT_ALLOW_CPU_FALLBACK:-0}" = "1" ]; then
      export LEROBOT_INLINE_CUDA_GUARD=0
    else
      export LEROBOT_INLINE_CUDA_GUARD=1
    fi
    export OMP_NUM_THREADS="${LOCAL_CPU_THREADS}"
    export MKL_NUM_THREADS="${LOCAL_CPU_THREADS}"
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    PYTHONPATH="${LEROBOT_ROOT}/src:${LEROBOT_ROOT}/skillVLA/libero/configs/train_skills/FSQ/src:${LIBERO_REPO_ROOT}" \
      "${EVAL_PYTHON}" "${SRC_DIR}/run_eval.py" \
        --policy.path="${POLICY_PATH}" \
        --policy.fsq_path="${FSQ_PATH}" \
        --policy.dino_model_path="${DINO_MODEL_PATH}" \
        --policy.tokenizer_path="${TOKENIZER_PATH}" \
        --policy.n_action_steps="${N_ACTION_STEPS}" \
        --policy.device=cuda \
        --policy.compile_model=false \
        --policy.gradient_checkpointing=false \
        --env.type="${STAGE1_EVAL_ENV_TYPE:-libero}" \
        --env.task="${TARGET_TASK}" \
        --env.fps=20 \
        --env.terminate_on_success=true \
        --env.task_ids="${worker_task_ids}" \
        --env.max_parallel_tasks="${MAX_PARALLEL_TASKS}" \
        --eval.batch_size="${EVAL_BATCH_SIZE}" \
        --eval.n_episodes="${N_EPISODES}" \
        --eval.use_async_envs=false \
        --eval.max_videos_per_task="${MAX_VIDEOS_PER_TASK}" \
        --eval.video_frame_stride="${VIDEO_FRAME_STRIDE}" \
        --eval.video_fps="${VIDEO_FPS}" \
        --eval.video_fullskill_overlay="${VIDEO_FULLSKILL_OVERLAY:-false}" \
        --eval.raw_videos="${RAW_VIDEOS:-true}" \
        --eval.record_skill_transitions="${RECORD_SKILL_TRANSITIONS:-true}" \
        --eval.skill_videos="${SKILL_VIDEOS:-false}" \
        --eval.presentation_videos="${PRESENTATION_VIDEOS:-false}" \
        --eval.presentation_video_size="${PRESENTATION_VIDEO_SIZE:-768}" \
        --eval.presentation_tint_alpha="${PRESENTATION_TINT_ALPHA:-0.2}" \
        --eval.skill_html="${SKILL_HTML_EFFECTIVE}" \
        --eval.skill_html_train_samples="${SKILL_HTML_TRAIN_SAMPLES}" \
        --eval.skill_html_skill_latents_path="${SKILL_LATENTS_PATH}" \
        --eval.skill_html_raw_dataset_dir="${RAW_DATASET_DIR}" \
        --eval.skill_html_image_key=observation.images.image \
        --eval.motion_plan_images="${MOTION_PLAN_IMAGES:-false}" \
        --eval.motion_plan_independent_base="${MOTION_PLAN_INDEPENDENT_BASE:-false}" \
        --eval.motion_plan_samples_per_skill="${MOTION_PLAN_SAMPLES_PER_SKILL:-4}" \
        --eval.goal_predicate_diagnostics="${PARTIAL_SUCCESS:-false}" \
        --output_dir="${EVAL_OUT_DIR}" \
        --job_name="${WANDB_RUN_NAME}_${worker_tag}" \
        --rename_map='{"observation.images.image2":"observation.images.wrist_image"}' \
        "${WANDB_ARGS[@]}"
  ) >"${log_prefix}.out" 2>"${log_prefix}.err" &
  WORKER_PIDS+=("$!")
  WORKER_LABELS+=("${worker_tag}")
  WORKER_MARKERS+=("${ready_marker}")
  WORKER_CUDA_MARKERS+=("${cuda_marker}")
  WORKER_ERR_LOGS+=("${log_prefix}.err")
  sleep "${EVAL_LOCAL_WORKER_STAGGER_SECONDS:-2}"
done

startup_timeout="${EVAL_STARTUP_TIMEOUT:-600}"
startup_elapsed=0
while (( startup_elapsed < startup_timeout )); do
  pending=0
  for index in "${!WORKER_PIDS[@]}"; do
    [ -f "${WORKER_MARKERS[index]}" ] && continue
    # A fast/resumed worker may exit between the marker check and ps. Keep
    # checking the other workers; their exit statuses are collected below.
    process_state="$(ps -o stat= -p "${WORKER_PIDS[index]}" 2>/dev/null | tr -d ' ' || true)"
    if [ -n "${process_state}" ] && [[ "${process_state}" != Z* ]]; then
      pending=1
    fi
  done
  (( pending == 1 )) || break
  sleep 5
  startup_elapsed=$((startup_elapsed + 5))
done
if (( startup_elapsed >= startup_timeout )); then
  echo "STARTUP GUARD: at least one worker did not finish imports in ${startup_timeout}s." >&2
  for pid in "${WORKER_PIDS[@]}"; do
    _stall_guard_kill_tree "${pid}" TERM
  done
  guard_requeue_current_job "STARTUP GUARD" \
    "evaluation imports did not complete within ${startup_timeout}s" \
    "Exclude the node and resubmit."
fi

if [ "${SBD_GPU_GUARD_CHILD:-0}" = 1 ] && [ -n "${SBD_GPU_GUARD_RUN_DIR:-}" ]; then
  touch "${SBD_GPU_GUARD_RUN_DIR}/ready"
fi

worker_status=0
cuda_failed=false
for index in "${!WORKER_PIDS[@]}"; do
  status=0
  wait "${WORKER_PIDS[index]}" || status=$?
  if [ -f "${WORKER_CUDA_MARKERS[index]}" ] || [ "${status}" -eq 86 ]; then
    cuda_failed=true
  fi
  if [ "${status}" -ne 0 ]; then
    worker_status="${status}"
    echo "worker ${WORKER_LABELS[index]} failed (${status}); stderr tail:" >&2
    tail -40 "${WORKER_ERR_LOGS[index]}" >&2 || true
  fi
done
# Never unlink while a peer may still hold/wait on this inode. On abnormal
# termination the OS releases flock; a later job always creates a fresh path.
[ -z "${EVAL_MODEL_LOAD_LOCK}" ] || rm -f -- "${EVAL_MODEL_LOAD_LOCK}"
if [ "${cuda_failed}" = true ]; then
  _gpu_guard_requeue_current_job
fi
if [ "${worker_status}" -ne 0 ]; then
  exit "${worker_status}"
fi

# Array workers finish independently.  Serialize the inexpensive report merge
# so concurrent workers cannot overwrite the same temporary chart.  The last
# worker to finish sees every chunk metric and leaves the complete result;
# single-job evaluations follow the exact same path.
echo "MERGE STAGE-1 EVAL METRICS"
(
  flock -x 9
  "${EVAL_PYTHON}" "${SRC_DIR}/merge_eval_chunks.py" \
    --out_dir="${EVAL_OUT_DIR}" \
    --expected_tasks="${EVAL_EXPECTED_TASKS}"
  if [ "${ATTENTION_MAP_ENABLED:-false}" = true ]; then
    "${EVAL_PYTHON}" "${SRC_DIR}/merge_attention_maps.py" \
      --out_dir="${EVAL_OUT_DIR}" \
      --expected_tasks="${EVAL_EXPECTED_TASKS}"
  fi
) 9>"${EVAL_OUT_DIR}/.merge_eval_chunks.lock"

echo "DONE -> ${EVAL_OUT_DIR}"
