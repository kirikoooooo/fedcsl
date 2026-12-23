#!/usr/bin/env bash
# Reuse the final-round checkpoints from the 20-round UEA30 screen and evaluate
# downstream label efficiency with a 1% stratified subset.
set -u

cd "$(dirname "$0")/.."
mkdir -p task_logs/uea30_ft1pct

PY=/opt/conda/envs/fedcsl/bin/python
LOG_DIR=task_logs/uea30_ft1pct
CONFIG="${CONFIG:-config/configUEA30Hetero.yml}"
ALPHAS="${ALPHAS:-0.1 10.0}"
FT_SEEDS="${FT_SEEDS:-3}"
TIMEOUT_SEC="${TIMEOUT_SEC:-3600}"
SHARD_INDEX="${SHARD_INDEX:-0}"
SHARD_COUNT="${SHARD_COUNT:-1}"
ONLY_READY="${ONLY_READY:-0}"

DATASETS=(
  ArticularyWordRecognition AtrialFibrillation BasicMotions CharacterTrajectories
  Cricket DuckDuckGeese EigenWorms Epilepsy EthanolConcentration ERing
  FaceDetection FingerMovements HandMovementDirection Handwriting Heartbeat
  InsectWingbeat JapaneseVowels Libras LSST MotorImagery NATOPS PenDigits
  PEMS-SF PhonemeSpectra RacketSports SelfRegulationSCP1 SelfRegulationSCP2
  SpokenArabicDigits StandWalkJump UWaveGestureLibrary
)

if [[ -n "${DATASETS_FILTER:-}" ]]; then
  read -ra DATASETS <<< "${DATASETS_FILTER}"
fi

pick_checkpoint() {
  local dataset="$1" alpha="$2"
  local pattern="checkpoint/${dataset}/*ueahetero_${dataset}_a${alpha}_${dataset}_model.pt"
  local files
  files=$(compgen -G "${pattern}" || true)
  if [[ -z "${files}" ]]; then
    return 1
  fi
  ls -1t ${files} | head -1
}

run_cell() {
  local dataset="$1" alpha="$2"
  local stem="ft1pct_${dataset}_a${alpha}"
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
      client_workers=10
      ;;
  esac

  local ckpt
  ckpt=$(pick_checkpoint "${dataset}" "${alpha}") || {
    if [[ "${ONLY_READY}" == "1" ]]; then
      echo "[$(date -Is)] SKIP missing checkpoint ${dataset} alpha=${alpha}" \
        | tee -a "${LOG_DIR}/driver_shard${SHARD_INDEX}.log"
      return 0
    fi
    printf 'checkpoint not found for %s alpha=%s\n' "${dataset}" "${alpha}" >"${fail_marker}"
    return 1
  }

  echo "[$(date -Is)] START ${dataset} alpha=${alpha} ckpt=${ckpt}" \
    | tee -a "${LOG_DIR}/driver_shard${SHARD_INDEX}.log"
  timeout --signal=TERM --kill-after=60 "${TIMEOUT_SEC}" \
    env LC_ALL=C FEDCSL_SVM_WORKERS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      CUDA_VISIBLE_DEVICES=0 "${PY}" -u FedCSL_All.py \
        -dataset "${dataset}" \
        --config "${CONFIG}" \
        --num-client 10 \
        --num-rounds 0 \
        --dirichlet-alpha "${alpha}" \
        --seed 42 \
        --batch-size "${batch_size}" \
        --server-gpu 0 \
        --client-gpus 0 \
        --client-workers "${client_workers}" \
        --load-state "${ckpt}" \
        --ft-ratios 0.01 \
        --ft-seeds "${FT_SEEDS}" \
        --ft-val-split 0.2 \
        --ft-min-samples 50 \
        --description "uea30ft1_${dataset}_a${alpha}" \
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
  echo "[$(date -Is)] END ${dataset} alpha=${alpha} status=${status}" \
    | tee -a "${LOG_DIR}/driver_shard${SHARD_INDEX}.log"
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

echo "[$(date -Is)] SHARD ${SHARD_INDEX}/${SHARD_COUNT} DONE" \
  | tee -a "${LOG_DIR}/driver_shard${SHARD_INDEX}.log"
