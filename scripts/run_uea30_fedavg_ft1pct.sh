#!/usr/bin/env bash
# FedAvg 20-round pretrain + 1% frozen-encoder linear-head screen for UEA30.
set -u

cd "$(dirname "$0")/.."
PY=/opt/conda/envs/fedcsl/bin/python
CONFIG="${CONFIG:-config/configUEA30FedAvg.yml}"
LOG_DIR="${LOG_DIR:-task_logs/uea30_fedavg_ft1pct}"
ALPHAS="${ALPHAS:-0.1 10.0}"
FT_SEEDS="${FT_SEEDS:-3}"
TIMEOUT_SEC="${TIMEOUT_SEC:-21600}"
mkdir -p "${LOG_DIR}"

refresh_summary() {
  "${PY}" scripts/aggregate_uea30_ft1pct.py \
    >>"${LOG_DIR}/aggregate.log" 2>&1 || true
}

# Small datasets first.  The memory-heavy cells are intentionally last so they
# do not overlap the still-running FedCSL catch-up jobs.
DATASETS=(
  ArticularyWordRecognition AtrialFibrillation BasicMotions CharacterTrajectories
  Cricket ERing Epilepsy EthanolConcentration FingerMovements HandMovementDirection
  Handwriting Heartbeat JapaneseVowels LSST Libras NATOPS PenDigits PhonemeSpectra
  RacketSports SelfRegulationSCP1 SelfRegulationSCP2 SpokenArabicDigits
  StandWalkJump UWaveGestureLibrary FaceDetection DuckDuckGeese PEMS-SF
  InsectWingbeat EigenWorms MotorImagery
)
if [[ -n "${DATASETS_FILTER:-}" ]]; then
  read -ra DATASETS <<< "${DATASETS_FILTER}"
fi

run_cell() {
  local dataset="$1" alpha="$2"
  local stem="fedavg_ft1pct_${dataset}_a${alpha}"
  local log="${LOG_DIR}/${stem}.log"
  local done_marker="${LOG_DIR}/${stem}.done"
  local fail_marker="${LOG_DIR}/${stem}.failed"
  [[ -f "${done_marker}" ]] && return 0

  local batch_size=32
  local client_workers=1
  local extra=()
  case "${dataset}" in
    EigenWorms)
      batch_size=1
      client_workers=2
      extra=(-c True)
      ;;
    MotorImagery)
      batch_size=4
      extra=(-c True)
      ;;
    DuckDuckGeese)
      batch_size=16
      extra=(-c True)
      ;;
    PEMS-SF)
      batch_size=32
      extra=(-c True)
      ;;
    InsectWingbeat)
      batch_size=32
      client_workers=10
      ;;
  esac

  echo "[$(date -Is)] START FedAvg ${dataset} alpha=${alpha} batch=${batch_size} workers=${client_workers}" \
    | tee -a "${LOG_DIR}/driver.log"
  timeout --signal=TERM --kill-after=60 "${TIMEOUT_SEC}" \
    env LC_ALL=C FEDCSL_SVM_WORKERS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      CUDA_VISIBLE_DEVICES=0 "${PY}" -u FedCSL_All.py \
        -dataset "${dataset}" \
        --config "${CONFIG}" \
        --algo fedavg \
        --num-client 10 \
        --num-rounds 20 \
        --dirichlet-alpha "${alpha}" \
        --seed 42 \
        --batch-size "${batch_size}" \
        --server-gpu 0 \
        --client-gpus 0 \
        --client-workers "${client_workers}" \
        --eval-protocol svm \
        --eval-every-n-rounds 10000 \
        --eval-last-n-rounds 1 \
        --eval-skip-round0 \
        --ft-ratios 0.01 \
        --ft-seeds "${FT_SEEDS}" \
        --ft-val-split 0.2 \
        --ft-min-samples 50 \
        --description "uea30fedavg1_${dataset}_a${alpha}" \
        "${extra[@]}" \
        >"${log}" 2>&1
  local status=$?
  if [[ ${status} -eq 0 ]] && ! grep -Eq '^[[:space:]]*1\.00%[[:space:]]*\|' "${log}"; then
    printf 'missing 1%% downstream result; see %s\n' "${log}" >>"${log}"
    status=1
  fi
  if [[ ${status} -eq 0 ]]; then
    touch "${done_marker}"
  else
    printf 'status=%s at %s\n' "${status}" "$(date -Is)" >"${fail_marker}"
  fi
  echo "[$(date -Is)] END FedAvg ${dataset} alpha=${alpha} status=${status}" \
    | tee -a "${LOG_DIR}/driver.log"
}

refresh_summary
for dataset in "${DATASETS[@]}"; do
  for alpha in ${ALPHAS}; do
    run_cell "${dataset}" "${alpha}"
    refresh_summary
  done
done

echo "[$(date -Is)] FEDAVG UEA30 FT1PCT DONE" | tee -a "${LOG_DIR}/driver.log"
