#!/usr/bin/env bash
# SleepEDF non-IID quick diagnostic: alpha x client-count x method.
# Uses a fixed stratified diagnostic subset so each 20-round run is tractable.
set -u

cd "$(dirname "$0")/.."
mkdir -p task_logs/sleepedf_heterogeneity

PY=/opt/conda/envs/fedcsl/bin/python
LOG_DIR=task_logs/sleepedf_heterogeneity
TRAIN_FRACTION="${TRAIN_FRACTION:-0.1}"
TEST_FRACTION="${TEST_FRACTION:-0.2}"
ROUNDS="${ROUNDS:-20}"
ALPHAS="${ALPHAS:-0.1 10.0}"
KS="${KS:-10 50}"
METHODS="${METHODS:-fedavg fedcsl spilter_m2}"

run_cell() {
  local method="$1" k="$2" alpha="$3"
  local log="${LOG_DIR}/20r_${method}_k${k}_a${alpha}.log"
  local marker="${LOG_DIR}/20r_${method}_k${k}_a${alpha}.done"
  if [[ -f "${marker}" ]]; then
    echo "[$(date -Is)] SKIP ${method} K=${k} alpha=${alpha} (marker exists)" | tee -a "${LOG_DIR}/driver.log"
    return 0
  fi
  local config
  local -a extra=()
  case "${method}" in
    fedavg)
      config=config/configAVG_FT20.yml
      ;;
    fedcsl)
      config=config/configACF.yml
      ;;
    spilter_m2)
      config=config/configSpilter.yml
      extra=(--spilter-top-m 2 --scale-memory-cache)
      ;;
    *)
      echo "unknown method: ${method}" >&2
      return 2
      ;;
  esac

  echo "[$(date -Is)] START ${method} K=${k} alpha=${alpha}" | tee -a "${LOG_DIR}/driver.log"
  env LC_ALL=C FEDCSL_SVM_WORKERS=9 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    CUDA_VISIBLE_DEVICES=0 "${PY}" -u FedCSL_All.py \
      -dataset SleepEDF \
      --config "${config}" \
      --num-client "${k}" \
      --num-rounds "${ROUNDS}" \
      --dirichlet-alpha "${alpha}" \
      --seed 42 \
      --batch-size 32 \
      --server-gpu 0 \
      --client-gpus 0 \
      --client-workers 1 \
      --eval-protocol svm \
      --eval-every-n-rounds "${ROUNDS}" \
      --eval-last-n-rounds 10 \
      --eval-skip-round0 \
      --sleepedf-train-fraction "${TRAIN_FRACTION}" \
      --sleepedf-test-fraction "${TEST_FRACTION}" \
      --sleepedf-subset-seed 42 \
      --description "sleephetero_${method}_k${k}_a${alpha}" \
      "${extra[@]}" >"${log}" 2>&1
  local status=$?
  if [[ ${status} -eq 0 ]]; then
    touch "${marker}"
  fi
  echo "[$(date -Is)] END ${method} K=${k} alpha=${alpha} status=${status}" | tee -a "${LOG_DIR}/driver.log"
}

for method in ${METHODS}; do
  for k in ${KS}; do
    for alpha in ${ALPHAS}; do
      run_cell "${method}" "${k}" "${alpha}"
    done
  done
done

echo "[$(date -Is)] ALL DONE" | tee -a "${LOG_DIR}/driver.log"
