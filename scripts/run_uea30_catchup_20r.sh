#!/usr/bin/env bash
# Re-run UEA30 cells that need a dataset-specific memory setting.
# Usage: DATASETS="FaceDetection PEMS-SF ..." scripts/run_uea30_catchup_20r.sh
set -u

cd "$(dirname "$0")/.."
mkdir -p task_logs/uea30_heterogeneity

PY=/opt/conda/envs/fedcsl/bin/python
LOG_DIR=task_logs/uea30_heterogeneity
CONFIG="${CONFIG:-config/configUEA30Hetero.yml}"
ALPHAS="${ALPHAS:-0.1 10.0}"
TIMEOUT_SEC="${TIMEOUT_SEC:-14400}"
DATASETS="${DATASETS:-FaceDetection PEMS-SF MotorImagery DuckDuckGeese EigenWorms}"
TAG="${TAG:-catchup}"
BATCH_SIZE_OVERRIDE="${BATCH_SIZE:-}"
CLIENT_WORKERS_OVERRIDE="${CLIENT_WORKERS:-1}"

for dataset in ${DATASETS}; do
  batch_size=32
  ckpt_args=()
  case "${dataset}" in
    EigenWorms)
      batch_size=1
      ckpt_args=(-c True)
      ;;
    DuckDuckGeese|PEMS-SF|MotorImagery)
      ckpt_args=(-c True)
      ;;
  esac
  if [[ -n "${BATCH_SIZE_OVERRIDE}" ]]; then
    batch_size="${BATCH_SIZE_OVERRIDE}"
  fi

  for alpha in ${ALPHAS}; do
    stem="${TAG}_20r_${dataset}_a${alpha}"
    log="${LOG_DIR}/${stem}.log"
    done_marker="${LOG_DIR}/${stem}.done"
    fail_marker="${LOG_DIR}/${stem}.failed"
    [[ -f "${done_marker}" ]] && continue
    echo "[$(date -Is)] START ${dataset} alpha=${alpha} batch=${batch_size} ckpt=${ckpt_args[*]}" \
      | tee -a "${LOG_DIR}/${TAG}.log"
    timeout --signal=TERM --kill-after=60 "${TIMEOUT_SEC}" \
      env LC_ALL=C FEDCSL_SVM_WORKERS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        CUDA_VISIBLE_DEVICES=0 "${PY}" -u FedCSL_All.py \
          -dataset "${dataset}" \
          --config "${CONFIG}" \
          --num-client 10 \
          --num-rounds 20 \
          --dirichlet-alpha "${alpha}" \
          --seed 42 \
          --batch-size "${batch_size}" \
          --server-gpu 0 \
          --client-gpus 0 \
          --client-workers "${CLIENT_WORKERS_OVERRIDE}" \
          --eval-protocol svm \
          --eval-every-n-rounds 20 \
          --eval-last-n-rounds 1 \
          --eval-skip-round0 \
          "${ckpt_args[@]}" \
          --description "ueahetero_${dataset}_a${alpha}" \
          >"${log}" 2>&1
    status=$?
    if [[ ${status} -eq 0 ]]; then
      touch "${done_marker}"
    else
      printf 'status=%s at %s\n' "${status}" "$(date -Is)" >"${fail_marker}"
    fi
    echo "[$(date -Is)] END ${dataset} alpha=${alpha} status=${status}" \
      | tee -a "${LOG_DIR}/${TAG}.log"
  done
done
