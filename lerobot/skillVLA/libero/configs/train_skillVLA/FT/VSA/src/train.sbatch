#!/usr/bin/env bash
# NewTask FT: adapt a compatible Stage-1 core-exit VSA checkpoint to a new-task dataset.
#SBATCH --job-name=newtask_ft_vsa
#SBATCH --gres=gpu:1
#SBATCH --requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

# DataLoader transfers shared tensor file descriptors over Unix sockets.
# Match PT's limit to avoid truncated ancillary data ("0 items of ancdata").
FT_OPEN_FILES_HARD_LIMIT="$(ulimit -Hn)"
ulimit -Sn "${FT_OPEN_FILES_HARD_LIMIT}"
echo "open files: soft=$(ulimit -Sn) hard=${FT_OPEN_FILES_HARD_LIMIT}"

mkdir -p logs
SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_PATH="${NEWTASK_FT_VSA_CONFIG:-${SRC_DIR}/../vsa_ft_config.yaml}"
# Slurm spools this script, so SRC_DIR may be the spool directory.
RESOLVER="${NEWTASK_FT_VSA_RESOLVER:-${SRC_DIR}/newtask_ft_vsa_config.py}"

BOOTSTRAP_PYTHON="${NEWTASK_FT_BOOTSTRAP_PYTHON:-python3}"
eval "$("${BOOTSTRAP_PYTHON}" "${RESOLVER}" --config "${CONFIG_PATH}" --shell)"
if [[ "${SKILLVLA_BACKBONE:-pi05}" == groot_* ]]; then
  exec bash "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/train_skillVLA/PT/src/groot/run.sh" "${CONFIG_PATH}" ft VSA
fi

cd "${LEROBOT_ROOT}"
source "${PROJECT_ROOT}/.venv/bin/activate"

# Fail over to another GPU instead of silently running on CPU.
source "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/src/gpu_guard.sh"
require_cuda_or_requeue "${PROJECT_ROOT}/.venv/bin/python"
source "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/src/runtime_env.sh"
export PYTHONPATH="${LEROBOT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
unset LD_LIBRARY_PATH

echo "START NEWTASK FT (VSA)"
echo "host      : $(hostname)"
echo "warm start: ${VSA_CHECKPOINT_PATH}"
echo "arch      : ${ARCHITECTURE_LABEL} (contract inherited from checkpoint)"
echo "dataset   : ${SKILLVLA_DATASET_DIR}"
if [ "${FREEZE_EXPERT}" = true ]; then
  echo "frozen    : ALL Expert layers (including terminal layers), final Expert norm, action I/O, time MLP, skill broadcast"
  echo "trainable : Cond, bottleneck, visual bridge, and other normally trainable FT modules/auxiliary heads"
elif [ "${TRAIN_SKILL_PREFIX_ONLY:-false}" = true ]; then
  echo "frozen    : action-side Expert layers, final Expert norm, action I/O and shared time/skill/proprio projections"
  echo "trainable : first ${TRAINABLE_EXPERT_LAYERS} Expert layers, fullskill I/O/heads, Cond, bottleneck, bridges and auxiliaries"
elif [ "${TRAIN_BRIDGE_LAYERS_AND_HEAD:-false}" = true ]; then
  echo "frozen    : all Expert layers without visual connections, final norm, action input and time/skill/goal/proprio projections"
  echo "trainable : actual vision-connected Expert layers, action output head, Cond, bottleneck, bridges and auxiliaries"
elif [ "${FREEZE_SKILL_CORE:-false}" = true ]; then
  echo "freeze    : fullskill core/heads; last prefix Expert layer trains only when it reads vision"
  echo "trainable : last ${TRAINABLE_EXPERT_LAYERS} Expert layers, Action I/O/norm, Cond, bottleneck, bridges, auxiliaries"
elif [ "${FULL_UNFREEZE}" = true ]; then
  echo "frozen    : no additional Action-model freezing; DINO frozen=${FREEZE_VISION_ENCODER}; FSQ/external auxiliaries retain their normal frozen contract"
  echo "trainable : Cond, bottleneck, bridge, ALL Expert layers, action I/O, time MLP, skill broadcast, auxiliary heads"
elif [ "${UNFREEZE_SKILL_LAYERS}" = true ]; then
  echo "frozen    : action input, time MLP, skill broadcast"
  echo "trainable : Cond, bottleneck, bridge, ALL Expert layers, auxiliary heads, final Expert norm, action head"
elif [ "${UNFREEZE_ACTION_HEAD}" = true ]; then
  echo "frozen    : Expert motion core, action input, time MLP, skill broadcast"
  echo "trainable : Cond, bottleneck, bridge, last ${TRAINABLE_EXPERT_LAYERS} Expert layer(s), auxiliary heads, final Expert norm, action head"
else
  echo "frozen    : Expert motion core, final Expert norm, action I/O, time MLP, skill broadcast"
  echo "trainable : Cond, bottleneck, bridge, last ${TRAINABLE_EXPERT_LAYERS} Expert layer(s), auxiliary heads"
fi
if [ "${SKILL_FLOW_ACTIVE}" = true ]; then
  echo "loss      : main action flow + architecture auxiliaries + skill-${SKILL_LOSS_KIND:-flow}"
else
  echo "loss      : main action flow + architecture auxiliaries (skill auxiliary loss off)"
fi
echo "visual aux: enabled=${VISUAL_AUX_LOSS:-true} (Top/Wrist patch and vision XYZ/UV; start/current)"
echo "term loss : enabled=${TERMINATION_LOSS:-true} weight=${VLM_TERMINATION_LOSS_WEIGHT:-1.0}"
echo "dino      : frozen=${FREEZE_VISION_ENCODER} lr_scale=${DINO_LR_SCALE}"
echo "dsbc      : enabled=${DSBC_ENABLED} (10-step FRS, per-step 5*tanh, all-layer reader)"
echo "normalize : inherited from the warm-start checkpoint"
echo "schedule  : steps=${STEPS} mode=${SCHEDULER_MODE} warmup=${SCHEDULER_WARMUP_STEPS} lr=${LR}"
echo "retention : latest=${KEEP_CHECKPOINTS:--1} protected=${PROTECT_CHECKPOINTS:-[]} archive=${CHECKPOINT_ARCHIVE:-disabled}"
echo "output    : ${OUTPUT_DIR}"

if [ ! -e "${SKILLVLA_DATASET_DIR}" ]; then
  echo "Missing NewTask FT dataset: ${SKILLVLA_DATASET_DIR}" >&2
  exit 1
fi

source "${PROJECT_ROOT}/lerobot/skillVLA/libero/configs/src/stage_skillvla_dataset.sh"
export SKILLVLA_STAGE_DEREFERENCE_SYMLINKS="${DATASET_STAGING_DEREFERENCE:-false}"
stage_skillvla_dataset_on_node "${SKILLVLA_DATASET_DIR}" "NewTask FT dataset"
SKILLVLA_DATASET_DIR="${STAGED_SKILLVLA_DATASET_DIR}"
echo "staged dataset: ${SKILLVLA_DATASET_DIR}"

CONFIG_JSON="${OUTPUT_DIR}/checkpoints/last/pretrained_model/train_config.json"
if [ -f "${CONFIG_JSON}" ]; then
  echo "Checkpoint found; resuming from ${CONFIG_JSON}"
  # Model, optimizer, scheduler position, and W&B run all come from the checkpoint. Only what may
  # legitimately change between submissions is re-supplied: relocated output/data paths, and the
  # run length / cadence, so raising schedule.steps in the YAML continues a finished run.
  TRAIN_ARGS=(
    --resume=true
    --config_path="${CONFIG_JSON}"
    --output_dir="${OUTPUT_DIR}"
    --dataset.root="${SKILLVLA_DATASET_DIR}"
    --steps="${STEPS}"
    --log_freq="${LOG_FREQ}"
    --save_freq="${SAVE_FREQ}"
  )
elif [ -e "${OUTPUT_DIR}" ]; then
  echo "Output exists without a resumable checkpoint: ${OUTPUT_DIR}" >&2
  exit 1
else
  TRAIN_ARGS=(
    --dataset.repo_id="${REPO_ID}"
    --dataset.root="${SKILLVLA_DATASET_DIR}"
    --dataset.video_backend=pyav
    --policy.path="${VSA_CHECKPOINT_PATH}"
    --policy.newtask_ft_enabled=true
    --policy.newtask_ft_freeze_expert="${FREEZE_EXPERT}"
    --policy.vsa_top_crop_enabled="${VSA_TOP_CROP_ENABLED}"
    --policy.vsa_top_crop_zoom="${VSA_TOP_CROP_ZOOM}"
    --policy.bspline_gripper_action="${BSPLINE_GRIPPER_ACTION:-false}"
    --policy.newtask_ft_freeze_skill_core="${FREEZE_SKILL_CORE:-false}"
    --policy.newtask_ft_train_skill_prefix_only="${TRAIN_SKILL_PREFIX_ONLY:-false}"
    --policy.newtask_ft_train_bridge_layers_and_head="${TRAIN_BRIDGE_LAYERS_AND_HEAD:-false}"
    --policy.newtask_ft_unfreeze_action_head="${UNFREEZE_ACTION_HEAD}"
    --policy.newtask_ft_unfreeze_skill_layers="${UNFREEZE_SKILL_LAYERS}"
    --policy.newtask_ft_full_unfreeze="${FULL_UNFREEZE}"
    --policy.newtask_ft_skill_flow_loss="${SKILL_FLOW_LOSS}"
    --policy.newtask_ft_visual_aux_loss="${VISUAL_AUX_LOSS:-true}"
    --policy.vlm_termination_loss_weight="${VLM_TERMINATION_LOSS_WEIGHT:-1.0}"
    --policy.newtask_ft_dsbc_enabled="${DSBC_ENABLED}"
    --policy.fsq_path="${FSQ_PATH}"
    --policy.dino_model_path="${DINO_MODEL_PATH}"
    --policy.tokenizer_path="${TOKENIZER_PATH}"
    --policy.freeze_vision_encoder="${FREEZE_VISION_ENCODER}"
    --policy.dino_lr_scale="${DINO_LR_SCALE}"
    --policy.transition_jitter_pmax="${TRANSITION_JITTER_PMAX}"
    --policy.transition_jitter_pmax_percent="${TRANSITION_JITTER_PMAX_PERCENT}"
    --policy.transition_jitter_preserve_gripper="${TRANSITION_JITTER_PRESERVE_GRIPPER}"
    --policy.transition_jitter_early_start_pmax="${TRANSITION_JITTER_EARLY_START_PMAX}"
    --policy.transition_jitter_late_start_pmax="${TRANSITION_JITTER_LATE_START_PMAX}"
    --policy.transition_jitter_early_end_pmax="${TRANSITION_JITTER_EARLY_END_PMAX}"
    --policy.transition_jitter_late_end_pmax="${TRANSITION_JITTER_LATE_END_PMAX}"
    --policy.transition_jitter_distribution="${TRANSITION_JITTER_DISTRIBUTION}"
    --policy.vsa_debug_steps=0
    --policy.vsa_debug_schedule="${VSA_DEBUG_SCHEDULE}"
    --policy.dtype=bfloat16
    --policy.device=cuda
    --policy.push_to_hub=false
    --policy.compile_model=false
    --policy.optimizer_lr="${LR}"
    --policy.scheduler_mode="${SCHEDULER_MODE}"
    --policy.scheduler_warmup_steps="${SCHEDULER_WARMUP_STEPS}"
    --policy.scheduler_decay_steps="${SCHEDULER_DECAY_STEPS}"
    --output_dir="${OUTPUT_DIR}"
    --job_name="${RUN_NAME}"
    --batch_size="${BATCH_SIZE}"
    --steps="${STEPS}"
    --log_freq="${LOG_FREQ}"
    --save_freq="${SAVE_FREQ}"
    --eval_freq=0
    --wandb.enable="${WANDB_ENABLE}"
    --wandb.project="${WANDB_PROJECT}"
  )
fi

# Operational settings come from this submission's YAML on fresh AND resumed
# runs; keep the saved model/optimizer contract unchanged. The shared trainer
# prunes local checkpoints only after a complete save, or archives verified copies.
if [ "${DATASET_EPISODES:-null}" != null ]; then
  echo "training episodes: ${DATASET_EPISODES}"
  TRAIN_ARGS+=(--dataset.episodes="${DATASET_EPISODES}")
fi
TRAIN_ARGS+=(
  --batch_size="${BATCH_SIZE}"
  --num_workers="${NUM_WORKERS}"
  --dataloader_persistent_workers="${DATALOADER_PERSISTENT_WORKERS:-false}"
  --dataloader_prefetch_factor="${DATALOADER_PREFETCH_FACTOR:-4}"
  --policy.gradient_checkpointing="${GRADIENT_CHECKPOINTING:-false}"
  --policy.action_expert_checkpointing="${ACTION_EXPERT_CHECKPOINTING:-${GRADIENT_CHECKPOINTING:-false}}"
  --policy.skill_planner_checkpointing="${SKILL_PLANNER_CHECKPOINTING:-${GRADIENT_CHECKPOINTING:-false}}"
  --policy.vlm_checkpointing="${VLM_CHECKPOINTING:-${GRADIENT_CHECKPOINTING:-false}}"
  --policy.vision_checkpointing="${VISION_CHECKPOINTING:-${GRADIENT_CHECKPOINTING:-false}}"
  --checkpoint_archive="${CHECKPOINT_ARCHIVE:-}"
  --keep_checkpoints="${KEEP_CHECKPOINTS:--1}"
  --protect_checkpoints="${PROTECT_CHECKPOINTS:-[]}"
)
if [ -n "${DATALOADER_MULTIPROCESSING_CONTEXT:-}" ]; then
  TRAIN_ARGS+=(--dataloader_multiprocessing_context="${DATALOADER_MULTIPROCESSING_CONTEXT}")
fi
if [ -n "${DROID_IDLE_FILTER:-}" ]; then
  TRAIN_ARGS+=(--droid_idle_filter="${DROID_IDLE_FILTER}")
fi

MULTI_GPU_ARGS=()
if (( NUM_GPUS > 1 )); then
  MULTI_GPU_ARGS=(--multi_gpu --num_machines=1)
fi
PYTORCH_ALLOC_CONF=expandable_segments:True accelerate launch "${MULTI_GPU_ARGS[@]}" --num_processes="${NUM_GPUS}" \
  "${PROJECT_ROOT}/.venv/bin/lerobot-train" "${TRAIN_ARGS[@]}"

echo "DONE -> ${OUTPUT_DIR}"
