#!/usr/bin/env bash
# Local/existing-allocation shared DP/FSQ/pi05 launchers. Dataset preparation
# never calls this helper. CALVIN-specific VSA spatial build is a later stage.
calvin_submit_stage() {
  local stage="$1" config="$2"; shift 2
  local project configs shared resolver target variable dry=false
  project="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
  configs="$project/lerobot/skillVLA/calvin/configs"
  shared="$project/lerobot/skillVLA/libero/configs"
  export SBD_GLOBAL_CONFIG="$configs/global_config.yaml"
  export PYTHONPATH="$project/lerobot/src${PYTHONPATH:+:$PYTHONPATH}"
  local -a forwarded=()
  while (( $# )); do
    case "$1" in
      --dry-run) dry=true; shift ;;
      --config) config="${2:?missing YAML}"; shift 2 ;;
      --yonsei*) echo 'CALVIN model remote launch is not enabled by dataset preparation; download uses --yonsei.' >&2; return 2 ;;
      *) forwarded+=("$1"); shift ;;
    esac
  done
  case "$stage" in
    DP|FSQ)
      resolver="$shared/train_skills/src/train_skills_config.py"
      target="$shared/train_skills/$stage/submit_train_$(tr '[:upper:]' '[:lower:]' <<< "$stage").sh"
      variable=TRAIN_SKILLS_CONFIG
      if [[ "$dry" == true ]]; then
        "$project/.venv/bin/python" "$resolver" --config "$config" --stage "$(tr '[:upper:]' '[:lower:]' <<< "$stage")"
        return
      fi ;;
    pi05)
      resolver="$shared/train_pi05/PT/src/train_pi05_config.py"
      target="$shared/train_pi05/PT/submit_train.sh"
      variable=TRAIN_PI05_CONFIG
      if [[ "$dry" == true ]]; then
        "$project/.venv/bin/python" "$resolver" --config "$config"
        return
      fi ;;
    *) echo "Unknown CALVIN stage: $stage" >&2; return 2 ;;
  esac
  # A partial/receiving dataset is never eligible for training.
  "$project/.venv/bin/python" - "$configs/global_config.yaml" <<'PY'
import json, pathlib, sys, yaml
cfg=yaml.safe_load(pathlib.Path(sys.argv[1]).read_text())
root=next(p for p in pathlib.Path(sys.argv[1]).parents if (p/'lerobot/src/lerobot').is_dir())
data=root/cfg['dataset_root']/cfg['target_dataset']
verified=json.loads((data/'verification.json').read_text())
if not verified.get('verified') or not verified.get('videos_fully_decoded'):
    raise SystemExit('Complete and verify CALVIN data preparation before training')
PY
  unset TRAIN_DATA STAGE1_ARCHITECTURE_OVERRIDE TERMINATOR_ARCHITECTURE_OVERRIDE
  export "$variable=$config"
  source "$target" "${forwarded[@]}"
}
