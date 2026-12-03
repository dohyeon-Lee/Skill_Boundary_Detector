#!/usr/bin/env bash
# SkillVLA remote dispatch is handled by PT/FT submit_train.sh.
droid_pi05_submit() {
  local config="$1"; shift
  local project shared resolver dry=false
  project="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd)"
  shared="${project}/lerobot/skillVLA/libero/configs/src"
  resolver="${project}/lerobot/skillVLA/droid/configs/train_pi05/PT/src/train_pi05_config.py"
  export SBD_GLOBAL_CONFIG="${project}/lerobot/skillVLA/droid/configs/global_config.yaml"
  export PYTHONPATH="${project}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
  source "${shared}/submit_args.sh"
  while (( $# )); do
    case "$1" in
      --config) config="${2:?missing YAML}"; shift 2 ;;
      --dry-run) dry=true; shift ;;
      *) echo "Unknown DROID pi05 option: $1" >&2; return 2 ;;
    esac
  done
  if [[ -f "$(dirname "$config")/global_config.yaml" ]]; then
    export SBD_GLOBAL_CONFIG="$(dirname "$config")/global_config.yaml"
  fi
  if [[ "$dry" == true ]]; then
    "${project}/.venv/bin/python" "$resolver" --config "$config"
    return
  fi
  "${project}/.venv/bin/python" "$resolver" --config "$config" --prepare-inputs --check >/dev/null
  source "${shared}/snapshot_config.sh"
  local live_config="$config"
  config="$(snapshot_config "$config")"
  "${project}/.venv/bin/python" "$resolver" --config "$live_config" --freeze-common "$(dirname "$config")"
  local settings
  settings="$("${project}/.venv/bin/python" "$resolver" --config "$config" --shell --check)" || return
  eval "$settings"
  source "${shared}/submit_job.sh"
  mkdir -p "${PI05_WORK_DIR}/logs"
  cd "${PI05_WORK_DIR}"
  local -a options=(--job-name="DROID_pi05_${PI05_STAGE}" --gres=gpu:1
    --cpus-per-task="${PI05_CPUS}" --mem="${PI05_MEMORY}" --time="${PI05_TIME}"
    --output="${PI05_WORK_DIR}/logs/%x_%j.out" --error="${PI05_WORK_DIR}/logs/%x_%j.err")
  [[ -z "$PI05_PARTITION" ]] || options+=(--partition="$PI05_PARTITION")
  [[ -z "$PI05_QOS" ]] || options+=(--qos="$PI05_QOS")
  [[ -z "$PI05_NODELIST" ]] || options+=(--nodelist="$PI05_NODELIST")
  [[ -z "$PI05_EXCLUDE" ]] || options+=(--exclude="$PI05_EXCLUDE")
  submit_job "${options[@]}" "${PI05_WORK_DIR}/src/train.sbatch" "$config"
}
