#!/usr/bin/env bash
# SleepEDF Dirichlet-alpha matrix, matching the HAR/LSST main-table protocol.
#
# Rows: FedAvg, FedProx, FedBYOL, FedU2, Orchestra, FedCSL, Spilter-m1/m2/m4
# Alphas: 0.05, 0.1, 0.3, 0.5, 1.0, 10.0
# Protocol: K=10, 200 rounds, one local epoch, batch=32, lr from each method config,
#           final-10-round mean test SVM accuracy.
#
# Resumable: one marker per completed (method, alpha) cell. Override METHODS or
# ALPHAS (space-separated) to run a partial slice.

set -euo pipefail

if [[ "${RUN_ALPHA:-0}" != "1" ]]; then
  echo "[skip] SleepEDF alpha matrix disabled (set RUN_ALPHA=1 to enable)."
  exit 0
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

PY_BIN="${PY_BIN:-/opt/conda/envs/fedcsl/bin/python}"
GPU="${GPU:-0}"
WORKERS="${WORKERS:-4}"
K="${K:-10}"
ROUNDS="${ROUNDS:-200}"
ALPHAS="${ALPHAS:-0.05 0.1 0.3 0.5 1.0 10.0}"
METHODS="${METHODS:-spilter_m2 spilter_m4 spilter_m1 fedcsl fedavg fedprox fedbyol fedu2 orchestra}"
SVM_WORKERS="${FEDCSL_SVM_WORKERS:-9}"

LOG_DIR="task_logs/sleepedf"
MARK_DIR="${LOG_DIR}/markers"
mkdir -p "${LOG_DIR}" "${MARK_DIR}"

FAILED=0

run_cell() {
  local method="$1" alpha="$2" config="$3"
  shift 3
  local marker="${MARK_DIR}/alpha_${method}_${alpha}.done"
  local log="${LOG_DIR}/alpha_${method}_dir${alpha}.log"
  if [[ -f "${marker}" ]]; then
    echo "[skip] ${method} alpha=${alpha}: marker exists"
    return 0
  fi
  echo "===== [$(date '+%F %T')] START alpha/${method} alpha=${alpha} =====" | tee -a "${log}"
  if env LC_ALL=C FEDCSL_SVM_WORKERS="${SVM_WORKERS}" \
      "${PY_BIN}" -u FedCSL_All.py \
        -dataset SleepEDF \
        --config "${config}" \
        --dirichlet-alpha "${alpha}" \
        --seed 42 \
        --batch-size 32 \
        --num-client "${K}" \
        --num-rounds "${ROUNDS}" \
        --server-gpu "${GPU}" \
        --client-gpus "${GPU}" \
        --client-workers "${WORKERS}" \
        --eval-protocol svm \
        --eval-last-n-rounds 10 \
        --eval-skip-round0 \
        --eval-every-n-rounds 10000 \
        --description "sleepedf_alpha_${method}_dir${alpha}" \
        "$@" >> "${log}" 2>&1; then
    touch "${marker}"
    echo "===== [$(date '+%F %T')] DONE alpha/${method} alpha=${alpha} =====" | tee -a "${log}"
  else
    local rc=$?
    echo "===== [$(date '+%F %T')] FAILED alpha/${method} alpha=${alpha} rc=${rc} =====" | tee -a "${log}"
    FAILED=$((FAILED + 1))
  fi
}

for alpha in ${ALPHAS}; do
  for method in ${METHODS}; do
    case "${method}" in
      fedavg)     run_cell fedavg     "${alpha}" config/configAVG.yml ;;
      fedprox)    run_cell fedprox    "${alpha}" config/configFedProx.yml ;;
      fedbyol)    run_cell fedbyol    "${alpha}" config/configBYOL.yml ;;
      fedu2)      run_cell fedu2      "${alpha}" config/configFedU2.yml ;;
      orchestra)  run_cell orchestra  "${alpha}" config/configOrchestra.yml ;;
      fedcsl)     run_cell fedcsl     "${alpha}" config/configACF.yml ;;
      spilter_m1) run_cell spilter_m1 "${alpha}" config/configSpilter.yml --spilter-top-m 1 ;;
      spilter_m2) run_cell spilter_m2 "${alpha}" config/configSpilter.yml --spilter-top-m 2 ;;
      spilter_m4) run_cell spilter_m4 "${alpha}" config/configSpilter.yml --spilter-top-m 4 ;;
      *) echo "[error] unknown method: ${method}" >&2; FAILED=$((FAILED + 1)) ;;
    esac
  done
done

echo "===== [$(date '+%F %T')] SleepEDF ALPHA MATRIX END: ${FAILED} failed ====="
exit "${FAILED}"
