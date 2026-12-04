#!/usr/bin/env bash
# Run inside the destination server's one-GPU allocation; this script does not request a GPU.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="${SBD_RESUME_PROJECT_ROOT:-}"
DATASET=""; CHECKPOINT=""; TOKENIZER=""; FSQ=""; STEPS=50000; WORKERS=8; CHECKPOINTING=false; DRY=false
while (( $# )); do
  case "$1" in
    --project-root) PROJECT="${2:?missing project directory}"; shift 2 ;;
    --checkpoint) CHECKPOINT="${2:?missing 004000 directory}"; shift 2 ;;
    --dataset-root) DATASET="${2:?missing built dataset directory}"; shift 2 ;;
    --tokenizer) TOKENIZER="${2:?missing tokenizer directory}"; shift 2 ;;
    --fsq) FSQ="${2:?missing FSQ.pt}"; shift 2 ;;
    --steps) STEPS="${2:?missing final total steps}"; shift 2 ;;
    --workers) WORKERS="${2:?missing worker count}"; shift 2 ;;
    --gradient-checkpointing) CHECKPOINTING="${2:?expected true or false}"; shift 2 ;;
    --dry-run) DRY=true; shift ;;
    *) echo "Usage: bash $0 --project-root PROJECT [--checkpoint PATH/004000] [--dataset-root DATA] [--tokenizer PATH] [--fsq FILE] [--steps TOTAL] [--workers N] [--gradient-checkpointing true|false] [--dry-run]" >&2; exit 2 ;;
  esac
done
if [[ -z "$PROJECT" ]]; then
  PROJECT="$HERE"
  while [[ ! -x "$PROJECT/.venv/bin/python" || ! -d "$PROJECT/lerobot/src/lerobot" ]]; do
    [[ "$PROJECT" != / ]] || { echo 'Pass --project-root for the destination checkout.' >&2; exit 2; }
    PROJECT="$(dirname -- "$PROJECT")"
  done
fi
PROJECT="$(cd -- "$PROJECT" && pwd)"
RUN='bs16_play_data_noops_joint_velocity_FSQ333_delta_pose_actual_2000_pt_tcp150_UV_Bspline_denoising_dualbottleneck_pi05vlm_9_9_noproprio_termbn_detach_vlmtermG_run5227577d6f_ity_ft_bs16_skillcore_skillbspline_ep5_ids933c8b8a_suffix9_76296'
OUTPUT="$PROJECT/outputs_DROID/skillVLA_FT/VSA/$RUN"
CHECKPOINT="${CHECKPOINT:-$OUTPUT/checkpoints/004000}"
DATASET="${DATASET:-$PROJECT/dataset_DROID/skillvla/coffee_making_v3_noops_joint_velocity/FSQ333_delta_pose_actual_2000_ft_tcp150_pcpt_meanpt_36358f64c6/skillvla}"
TOKENIZER="${TOKENIZER:-$PROJECT/models/paligemma-3b-pt-224-tokenizer}"
FSQ="${FSQ:-$(dirname -- "$DATASET")/FSQ.pt}"
PYTHON="$PROJECT/.venv/bin/python"
[[ -x "$PYTHON" && -x "$PROJECT/.venv/bin/accelerate" && -x "$PROJECT/.venv/bin/lerobot-train" ]] || { echo 'Install this checkout into PROJECT/.venv first.' >&2; exit 2; }
[[ "$STEPS" =~ ^[0-9]+$ && "$STEPS" -gt 4000 && "$WORKERS" =~ ^[0-9]+$ ]] || { echo 'steps must be the final total (>4000); workers must be nonnegative.' >&2; exit 2; }
[[ "$CHECKPOINTING" == true || "$CHECKPOINTING" == false ]] || { echo 'gradient-checkpointing must be true or false.' >&2; exit 2; }
"$PYTHON" - "$CHECKPOINT" "$DATASET" "$TOKENIZER" "$FSQ" <<'PY'
from pathlib import Path
import json,sys,struct
cp,data,tokenizer,fsq=map(Path,sys.argv[1:])
assert cp.name=='004000' and cp.is_dir(),cp
assert data.is_dir() and (data/'meta/info.json').is_file(),data
assert tokenizer.is_dir(),tokenizer
assert fsq.is_file(),fsq
cfg=json.loads((cp/'pretrained_model/train_config.json').read_text());policy=json.loads((cp/'pretrained_model/config.json').read_text())
assert json.loads((cp/'training_state/training_step.json').read_text())['step']==4000
assert cfg['batch_size']==16 and cfg['dataset']['episodes']==[15,18,24,30,32]
assert cfg['wandb']['run_id']=='x7hb1iis'
assert policy['newtask_ft_freeze_skill_core'] and not policy['newtask_ft_train_skill_prefix_only']
for key in ('gradient_checkpointing','action_expert_checkpointing','skill_planner_checkpointing','vlm_checkpointing','vision_checkpointing'):assert policy[key] is False,key
for rel in ('pretrained_model/model.safetensors','training_state/optimizer_state.safetensors','training_state/rng_state.safetensors'):
 f=cp/rel
 with f.open('rb') as stream:
  n=struct.unpack('<Q',stream.read(8))[0];assert 0<n<64*1024**2;h=json.loads(stream.read(n))
 assert max(v['data_offsets'][1] for k,v in h.items() if k!='__metadata__')+n+8==f.stat().st_size,rel
for name in ('optimizer_param_groups.json','scheduler_state.json'):json.loads((cp/'training_state'/name).read_text())
print('Validated complete suffix9 FT4000 checkpoint; optimizer/scheduler/RNG will be restored.')
PY
export PYTHONPATH="$PROJECT/lerobot/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
COMMAND=("$PROJECT/.venv/bin/accelerate" launch --num_processes=1 --num_machines=1 --mixed_precision=no
  "$PROJECT/.venv/bin/lerobot-train"
  --resume=true --config_path="$CHECKPOINT/pretrained_model/train_config.json"
  --output_dir="$OUTPUT" --dataset.root="$DATASET"
  --policy.tokenizer_path="$TOKENIZER" --policy.fsq_path="$FSQ"
  --policy.gradient_checkpointing="$CHECKPOINTING" --policy.action_expert_checkpointing="$CHECKPOINTING"
  --policy.skill_planner_checkpointing="$CHECKPOINTING" --policy.vlm_checkpointing="$CHECKPOINTING" --policy.vision_checkpointing="$CHECKPOINTING"
  --steps="$STEPS" --batch_size=16 --num_workers="$WORKERS"
  --wandb.enable=true --wandb.entity=dohyeonlee-postech --wandb.project=DROID_SkillVLA_FT --wandb.run_id=x7hb1iis)
if [[ "$DRY" == true ]]; then printf '%q ' "${COMMAND[@]}"; printf '\n'; exit 0; fi
mkdir -p -- "$OUTPUT"
exec 9>"$OUTPUT/.suffix9_ft4k_resume.lock"
flock -n 9 || { echo 'Another resume using this output directory is already running.' >&2; exit 1; }
"${COMMAND[@]}"
