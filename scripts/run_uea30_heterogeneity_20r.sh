#!/usr/bin/env bash
# Screen the 30 original UEA datasets with full FedCSL under two heterogeneity levels.
set -u

cd "$(dirname "$0")/.."
mkdir -p task_logs/uea30_heterogeneity

PY=/opt/conda/envs/fedcsl/bin/python
LOG_DIR=task_logs/uea30_heterogeneity
ROUNDS="${ROUNDS:-20}"
ALPHAS="${ALPHAS:-0.1 10.0}"
CONFIG="${CONFIG:-config/configUEA30Hetero.yml}"
TIMEOUT_SEC="${TIMEOUT_SEC:-7200}"
SHARD_INDEX="${SHARD_INDEX:-0}"
SHARD_COUNT="${SHARD_COUNT:-1}"

DATASETS=(
  ArticularyWordRecognition
  AtrialFibrillation
  BasicMotions
  CharacterTrajectories
  Cricket
  DuckDuckGeese
  EigenWorms
  Epilepsy
  EthanolConcentration
  ERing
  FaceDetection
  FingerMovements
  HandMovementDirection
  Handwriting
  Heartbeat
  InsectWingbeat
  JapaneseVowels
  Libras
  LSST
  MotorImagery
  NATOPS
  PenDigits
  PEMS-SF
  PhonemeSpectra
  RacketSports
  SelfRegulationSCP1
  SelfRegulationSCP2
  SpokenArabicDigits
  StandWalkJump
  UWaveGestureLibrary
)

run_cell() {
  local dataset="$1" alpha="$2"
  local stem="20r_${dataset}_a${alpha}"
  local log="${LOG_DIR}/${stem}.log"
  local done_marker="${LOG_DIR}/${stem}.done"
  local fail_marker="${LOG_DIR}/${stem}.failed"
  if [[ -f "${done_marker}" ]]; then
    echo "[$(date -Is)] SKIP ${dataset} alpha=${alpha}" | tee -a "${LOG_DIR}/driver_shard${SHARD_INDEX}.log"
    return 0
  fi
  rm -f "${fail_marker}"
  echo "[$(date -Is)] START ${dataset} alpha=${alpha}" | tee -a "${LOG_DIR}/driver_shard${SHARD_INDEX}.log"
  timeout --signal=TERM --kill-after=60 "${TIMEOUT_SEC}" \
    env LC_ALL=C FEDCSL_SVM_WORKERS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      CUDA_VISIBLE_DEVICES=0 "${PY}" -u FedCSL_All.py \
        -dataset "${dataset}" \
        --config "${CONFIG}" \
        --num-client 10 \
        --num-rounds "${ROUNDS}" \
        --dirichlet-alpha "${alpha}" \
        --seed 42 \
        --batch-size 32 \
        --server-gpu 0 \
        --client-gpus 0 \
        --client-workers 1 \
        --eval-protocol svm \
        --eval-every-n-rounds "${ROUNDS}" \
        --eval-last-n-rounds 1 \
        --eval-skip-round0 \
        --description "ueahetero_${dataset}_a${alpha}" \
        >"${log}" 2>&1
  local status=$?
  if [[ ${status} -eq 0 ]]; then
    touch "${done_marker}"
  else
    printf 'status=%s at %s\n' "${status}" "$(date -Is)" >"${fail_marker}"
  fi
  echo "[$(date -Is)] END ${dataset} alpha=${alpha} status=${status}" | tee -a "${LOG_DIR}/driver_shard${SHARD_INDEX}.log"
}

for i in "${!DATASETS[@]}"; do
  if (( i % SHARD_COUNT != SHARD_INDEX )); then
    continue
  fi
  dataset="${DATASETS[$i]}"
  for alpha in ${ALPHAS}; do
    run_cell "${dataset}" "${alpha}"
  done
done

echo "[$(date -Is)] SHARD ${SHARD_INDEX}/${SHARD_COUNT} DONE" | tee -a "${LOG_DIR}/driver_shard${SHARD_INDEX}.log"
