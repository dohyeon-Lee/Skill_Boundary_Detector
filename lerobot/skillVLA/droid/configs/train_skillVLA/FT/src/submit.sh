#!/usr/bin/env bash
# Reuse shared resolvers/trainers; retain DROID logs, frozen YAML and server routing.
droid_ft_submit() {
  local component="$1" config="$2"; shift 2
  local project shared resolver dry=false
  project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../../.." && pwd)"
  shared="${project}/lerobot/skillVLA/libero/configs"
  export PYTHONPATH="${project}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
  export SBD_GLOBAL_CONFIG="${project}/lerobot/skillVLA/droid/configs/global_config.yaml"
  export SBD_GPU_GUARD_TERMINAL_ON_OOM=1
  local -a forwarded=()
  while (( $# )); do
    case "$1" in
      --config) config="${2:?missing YAML}"; shift 2 ;;
      --dry-run) dry=true; shift ;;
      *) forwarded+=("$1"); shift ;;
    esac
  done
  if [[ -f "$(dirname "$config")/global_config.yaml" ]]; then
    export SBD_GLOBAL_CONFIG="$(dirname "$config")/global_config.yaml"
  fi
  if [[ "$component" == VSA ]]; then
    resolver="${shared}/train_skillVLA/FT/VSA/src/newtask_ft_vsa_config.py"
  elif [[ "$component" == Predictor ]]; then
    resolver="${shared}/train_skillVLA/PT/src/auxiliary/auxiliary_train_config.py"
  else
    echo 'Supported DROID FT components: VSA, Predictor' >&2; return 2
  fi
  if [[ "$dry" == true ]]; then
    "${project}/.venv/bin/python" "$resolver" --config "$config"
    return
  fi
  "${project}/.venv/bin/python" "$resolver" --config "$config" --shell >/dev/null
  unset TRAIN_DATA STAGE1_ARCHITECTURE_OVERRIDE TERMINATOR_ARCHITECTURE_OVERRIDE
  if [[ "$component" == VSA ]]; then
    export NEWTASK_FT_VSA_CONFIG="$config"
    export NEWTASK_FT_VSA_SUBMIT_DIR="${project}/lerobot/skillVLA/droid/configs/train_skillVLA/FT/VSA"
    export NEWTASK_FT_VSA_JOB_NAME=DROID_SkillVLA_FT
    source "${shared}/train_skillVLA/FT/VSA/submit_train.sh" "${forwarded[@]}"
  else
    export SKILL_AUX_TRAIN_CONFIG="$config"
    export SKILL_AUX_SUBMIT_DIR="${project}/lerobot/skillVLA/droid/configs/train_skillVLA/FT/Predictor"
    source "${shared}/train_skillVLA/PT/src/auxiliary/submit_auxiliary.sh" "${forwarded[@]}"
  fi
}
