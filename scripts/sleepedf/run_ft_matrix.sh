#!/usr/bin/env bash
# SleepEDF downstream label-efficiency matrix (protocol A).
#
# This fills the matrix already reported for HAR / FaceDetection / Epilepsy / LSST:
#   methods: FedCSL, Spilter-m2, Spilter-m4, FedAvg, FedBYOL, FedU2, Orchestra
#   ratios : 1%, 5%, 10%, 20%, 50%, 100% x 3 stratified seeds
#   pretrain: K=50, alpha=0.1, 20 rounds, seed=42, batch=32, one local epoch
#
# Non-SSL methods run the in-process frozen-encoder linear-head ablation. SSL
# checkpoints are stripped and handed to the main path with --load-state, matching
# the workflow used for the other datasets.
#
# Resumable: one marker per completed method under task_logs/sleepedf/markers/.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

PY_BIN="${PY_BIN:-/opt/conda/envs/fedcsl/bin/python}"
GPU="${GPU:-0}"
WORKERS="${WORKERS:-4}"
K="${K:-50}"
ROUNDS="${ROUNDS:-20}"
ALPHA="${ALPHA:-0.1}"
RATIOS="${RATIOS:-0.01,0.05,0.1,0.2,0.5,1.0}"
SVM_WORKERS="${FEDCSL_SVM_WORKERS:-9}"

LOG_DIR="task_logs/sleepedf"
MARK_DIR="${LOG_DIR}/markers"
mkdir -p "${LOG_DIR}" "${MARK_DIR}" checkpoint/SleepEDF

COMMON=(
  -dataset SleepEDF
  --num-client "${K}"
  --num-rounds "${ROUNDS}"
  --dirichlet-alpha "${ALPHA}"
  --seed 42
  --batch-size 32
  --server-gpu "${GPU}"
  --client-gpus "${GPU}"
  --client-workers "${WORKERS}"
  --eval-protocol svm
  --eval-last-n-rounds 1
  --eval-skip-round0
  --eval-every-n-rounds 10000
)

FAILED=0

run_steps() {
  local name="$1"
  shift
  local marker="${MARK_DIR}/ft_${name}.done"
  local log="${LOG_DIR}/ft_${name}.log"
  if [[ -f "${marker}" ]]; then
    echo "[skip] ${name}: marker exists (${marker})"
    return 0
  fi
  echo "===== [$(date '+%F %T')] START ft/${name} =====" | tee -a "${log}"
  if "$@" >> "${log}" 2>&1; then
    touch "${marker}"
    echo "===== [$(date '+%F %T')] DONE ft/${name} =====" | tee -a "${log}"
  else
    local rc=$?
    echo "===== [$(date '+%F %T')] FAILED ft/${name} rc=${rc} =====" | tee -a "${log}"
    FAILED=$((FAILED + 1))
  fi
}

run_plain() {
  local name="$1" config="$2"
  shift 2
  run_steps "${name}" env LC_ALL=C FEDCSL_SVM_WORKERS="${SVM_WORKERS}" \
    "${PY_BIN}" -u FedCSL_All.py "${COMMON[@]}" \
    --config "${config}" \
    --description "ft20r_sleepedf_${name}" \
    --ft-ratios "${RATIOS}" --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50 \
    "$@"
}

run_ssl() {
  local name="$1" config="$2"
  local marker="${MARK_DIR}/ft_${name}.done"
  local log="${LOG_DIR}/ft_${name}.log"
  if [[ -f "${marker}" ]]; then
    echo "[skip] ${name}: marker exists (${marker})"
    return 0
  fi
  echo "===== [$(date '+%F %T')] START ft/${name} (SSL two-step) =====" | tee -a "${log}"
  local stripped="checkpoint/SleepEDF/${name}_final_round_stripped.pt"
  local ckpt_glob="checkpoint/SleepEDF/*ft20r_sleepedf_${name}*_SleepEDF_model.pt"
  local existing_ckpt=""
  existing_ckpt="$(compgen -G "${ckpt_glob}" | sort | tail -n 1 || true)"
  local pretrain_ok=0
  if [[ -n "${existing_ckpt}" ]]; then
    echo "===== [$(date '+%F %T')] REUSE ft/${name} pretrained checkpoint: ${existing_ckpt} =====" | tee -a "${log}"
    pretrain_ok=1
  elif env LC_ALL=C FEDCSL_SVM_WORKERS="${SVM_WORKERS}" \
      "${PY_BIN}" -u FedCSL_All.py "${COMMON[@]}" --config "${config}" \
      --description "ft20r_sleepedf_${name}" >> "${log}" 2>&1; then
    pretrain_ok=1
  fi
  if [[ "${pretrain_ok}" -ne 1 ]]; then
    echo "===== [$(date '+%F %T')] FAILED ft/${name} pretrain =====" | tee -a "${log}"
    FAILED=$((FAILED + 1))
    return 0
  fi

  if ! "${PY_BIN}" scripts/strip_ssl_ckpt.py "${ckpt_glob}" "${stripped}" >> "${log}" 2>&1; then
    echo "===== [$(date '+%F %T')] FAILED ft/${name} strip =====" | tee -a "${log}"
    FAILED=$((FAILED + 1))
    return 0
  fi
  if env LC_ALL=C FEDCSL_SVM_WORKERS="${SVM_WORKERS}" \
      "${PY_BIN}" -u FedCSL_All.py -dataset SleepEDF --num-client "${K}" \
      --num-rounds 0 --dirichlet-alpha "${ALPHA}" --seed 42 --batch-size 32 \
      --server-gpu "${GPU}" --client-gpus "${GPU}" --client-workers "${WORKERS}" \
      --config config/configACF.yml --load-state "${stripped}" \
      --ft-ratios "${RATIOS}" --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50 \
      --description "ft20r_sleepedf_${name}_ft" >> "${log}" 2>&1; then
    touch "${marker}"
    echo "===== [$(date '+%F %T')] DONE ft/${name} =====" | tee -a "${log}"
  else
    echo "===== [$(date '+%F %T')] FAILED ft/${name} load-state =====" | tee -a "${log}"
    FAILED=$((FAILED + 1))
  fi
}

run_plain fedcsl     config/configACF.yml
run_plain spilter_m2 config/configSpilter.yml --spilter-top-m 2
run_plain spilter_m4 config/configSpilter.yml --spilter-top-m 4
run_plain fedavg     config/configAVG_FT20.yml
run_ssl   fedbyol    config/configBYOL.yml
run_ssl   fedu2      config/configFedU2.yml
run_ssl   orchestra  config/configOrchestra.yml

echo "===== [$(date '+%F %T')] SleepEDF FT MATRIX END: ${FAILED} failed ====="
exit "${FAILED}"
