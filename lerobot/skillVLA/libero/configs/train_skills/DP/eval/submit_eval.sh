#!/usr/bin/env bash
# SkillVLA remote dispatch (direct execution only).
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  source "$(dirname "${BASH_SOURCE[0]}")/../../../../../remote.sh"
fi
set -euo pipefail
# Optional --JOB_ID reuses that Slurm allocation.
source "$(dirname "${BASH_SOURCE[0]}")/../../../src/submit_args.sh"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../../../../.." && pwd)"
CONFIG="${LIBERO_DP_EVAL_CONFIG:-${SCRIPT_DIR}/eval_config.yaml}"
MODE=submit
REPORT_ONLY=false
HF_ARGS=()
HF_REQUESTED=false
while [ "$#" -gt 0 ]; do
  case "$1" in
    --config) CONFIG="${2:?--config requires a YAML path}"; shift 2 ;;
    --dry-run) MODE=plan; HF_ARGS+=(--dry-run); shift ;;
    --prepare-runpod|--download-only) HF_REQUESTED=true; HF_ARGS+=("$1"); shift ;;
    --local) MODE=local; shift ;;
    --report-only) REPORT_ONLY=true; MODE=local; shift ;;
    *) echo "Usage: $0 [--config FILE] [--dry-run|--local|--report-only]" >&2; exit 2 ;;
  esac
done
PYTHON="${PROJECT_ROOT}/.venv/bin/python"
if [ "${SBD_EVAL_HF_READY:-0}" != 1 ]; then
  SERVER="$("${PYTHON}" "${SCRIPT_DIR}/../../../src/global_config_loader.py" --key server)"
  if [ "${SERVER}" = runpod ] || [ "${HF_REQUESTED}" = true ]; then
    exec "${PYTHON}" "${PROJECT_ROOT}/tools/runpod/prepare_eval.py" --config "${CONFIG}" "${HF_ARGS[@]}"
  fi
fi
export PYTHONPATH="${PROJECT_ROOT}/lerobot/src${PYTHONPATH:+:${PYTHONPATH}}"
# Freeze before validation so its exported settings and the compute-node run
# cannot observe different edits of the live YAML.
if [ "${MODE}" != plan ]; then
  source "${SCRIPT_DIR}/../../../src/snapshot_config.sh"
  CONFIG="$(snapshot_config "${CONFIG}")"
fi
if ! RESOLVED="$("${PYTHON}" "${SCRIPT_DIR}/src/config.py" --config "${CONFIG}" --shell)"; then
  echo "DP evaluation config failed; no job was submitted." >&2
  exit 1
fi
eval "${RESOLVED}"
export EVAL_OUT_DIR="${DP_ABLATION_OUTPUT_DIR}"
echo "Episodes: ${DP_ABLATION_EPISODE_COUNT:?standalone: true is required}"
echo "DP: history=${DP_ABLATION_N_OBS_STEPS}, max prediction=${DP_ABLATION_PREDICTION_HORIZON}; SBD uses ${DP_ABLATION_SBD_PREDICTION_HORIZON} step(s)"
echo "Partial build: ${DP_ABLATION_ARTIFACT_DIR}"
echo "Report: ${DP_ABLATION_OUTPUT_DIR}/index.html"
echo "Cache: ${DP_ABLATION_CACHE_STATUS}"
echo "GPU jobs: ${DP_ABLATION_NUM_GPUS:-1} (one GPU each; one full-corpus report)"
[ "${MODE}" = plan ] && exit 0
if [ "${DP_ABLATION_CACHE_READY}" = true ]; then
  REPORT_ONLY=true
  MODE=local
fi
if [ "${MODE}" = local ]; then
  EXTRA=()
  [ "${REPORT_ONLY}" = true ] && EXTRA+=(--report-only)
  [ "${REPORT_ONLY}" = true ] && export CUDA_VISIBLE_DEVICES=""
  if [ "${REPORT_ONLY}" != true ] && [ "${DP_ABLATION_DEVICE}" = cuda ]; then
    "${PYTHON}" -c 'import torch; assert torch.cuda.is_available(), "Run --local inside a GPU allocation, or submit without --local"'
  fi
  source "${SCRIPT_DIR}/../../../src/runtime_env.sh"
  export OMP_NUM_THREADS="${DP_ABLATION_CPUS}"
  export MKL_NUM_THREADS="${DP_ABLATION_CPUS}"
  export OPENBLAS_NUM_THREADS="${DP_ABLATION_CPUS}"
  exec "${PYTHON}" -u "${SCRIPT_DIR}/src/run_eval.py" --config "${CONFIG}" "${EXTRA[@]}"
fi
source "${SCRIPT_DIR}/../../../src/submit_job.sh"
mkdir -p "${SCRIPT_DIR}/logs"
cd "${SCRIPT_DIR}"
SBATCH_ARGS=(--job-name=LIBERO_DP_SBD_eval --partition="${DP_ABLATION_PARTITION}" --qos="${DP_ABLATION_QOS}"
  --cpus-per-task="${DP_ABLATION_CPUS}" --mem="${DP_ABLATION_MEM}" --time="${DP_ABLATION_TIME}"
  --export="ALL,LIBERO_DP_EVAL_DIR=${SCRIPT_DIR},LIBERO_DP_EVAL_CONFIG=${CONFIG}")
[ "${DP_ABLATION_DEVICE}" = cuda ] && SBATCH_ARGS+=(--gres="${DP_ABLATION_GRES}")
[ -n "${DP_ABLATION_NODELIST}" ] && SBATCH_ARGS+=(--nodelist="${DP_ABLATION_NODELIST}")
[ -n "${DP_ABLATION_EXCLUDE_NODES}" ] && SBATCH_ARGS+=(--exclude="${DP_ABLATION_EXCLUDE_NODES}")
if [ "${DP_ABLATION_NUM_GPUS:-1}" -gt 1 ]; then
  if [ "$(submit_job_scheduler)" != slurm ] || [ "${SBD_SLURM_SUBMIT_MODE:-sbatch}" != sbatch ]; then
    echo "Multi-GPU DP evaluation requires separate Slurm sbatch jobs (use --yonsei)." >&2
    exit 2
  fi
  mkdir -p "${DP_ABLATION_ARTIFACT_DIR}"
  POOL_WORK="$(mktemp -d "${DP_ABLATION_ARTIFACT_DIR}/pool-XXXXXX")"
  "${PYTHON}" "${SCRIPT_DIR}/src/slurm_pool.py" prepare \
    --settings-file "${DP_ABLATION_SETTINGS_FILE}" --work-dir "${POOL_WORK}"
  CACHE_ARGS=("${SBATCH_ARGS[@]}")
  CACHE_ARGS[0]=--job-name=LIBERO_DP_cache
  CACHE_ID="$(sbatch --parsable "${CACHE_ARGS[@]}" --array="0-$((DP_ABLATION_NUM_GPUS - 1))" \
    --export="ALL,LIBERO_DP_EVAL_DIR=${SCRIPT_DIR},LIBERO_DP_EVAL_CONFIG=${CONFIG},SBD_DP_POOL_WORK=${POOL_WORK},SBD_DP_POOL_STAGE=worker" \
    "${SCRIPT_DIR}/src/run_pool.sbatch")"
  CACHE_ID="${CACHE_ID%%;*}"
  [[ "${CACHE_ID}" =~ ^[0-9]+$ ]] || { echo "Could not identify GPU array job: ${CACHE_ID}" >&2; exit 1; }
  CPU_ARGS=(--job-name=LIBERO_DP_report --partition="${DP_BUILT_REPORT_CPU_PARTITION}"
    --qos="${DP_BUILT_REPORT_CPU_QOS}" --cpus-per-task="${DP_ABLATION_CPUS}" --mem="${DP_ABLATION_MEM}"
    --time="${DP_ABLATION_TIME}" --dependency="afterany:${CACHE_ID}"
    --export="ALL,LIBERO_DP_EVAL_DIR=${SCRIPT_DIR},LIBERO_DP_EVAL_CONFIG=${CONFIG},SBD_DP_POOL_WORK=${POOL_WORK},SBD_DP_POOL_STAGE=merge")
  [ -n "${DP_BUILT_REPORT_CPU_ACCOUNT}" ] && CPU_ARGS+=(--account="${DP_BUILT_REPORT_CPU_ACCOUNT}")
  if ! REPORT_ID="$(sbatch --parsable "${CPU_ARGS[@]}" "${SCRIPT_DIR}/src/run_pool.sbatch")"; then
    scancel "${CACHE_ID}"
    echo "Report submission failed; GPU array ${CACHE_ID} cancelled." >&2
    exit 1
  fi
  echo "GPU array: ${CACHE_ID}; CPU report: ${REPORT_ID}; plan: ${POOL_WORK}/pool.json"
  exit 0
fi
submit_job "${SBATCH_ARGS[@]}" "${SCRIPT_DIR}/src/run_eval.sbatch"
