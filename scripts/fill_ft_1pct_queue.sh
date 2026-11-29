#!/usr/bin/env bash
# 补跑 4 个缺失的 1% 档微调单元格（load-state，无需重新预训练）：
#   Epilepsy-TSTCC: FedBYOL / FedU2 / Orchestra
#   LSST:           Orchestra
# 注：Epilepsy 1% ≈ 74 样本（触发 8:2 val split）；LSST 1% ≈ 25 样本（<50，best-on-train）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

source /e/code_tools/miniconda3/etc/profile.d/conda.sh
conda activate CSL
PY_BIN="$(command -v python)"

GPU="${GPU:-0}"
WORKERS="${WORKERS:-6}"

fill() {
  local dataset="$1" tag="$2" method="$3" ckpt_dir="$4" ckpt_name="${5:-${method}}"
  local stripped="checkpoint/${ckpt_dir}/${ckpt_name}_final_round_stripped.pt"
  local log="task_logs/ft1p_${tag}_${method}.log"
  mkdir -p task_logs
  echo "===== [$(date '+%F %T')] fill 1%% ${method}/${tag} =====" | tee -a "${log}"
  "${PY_BIN}" -u FedCSL_All.py -dataset "${dataset}" --config config/configACF.yml \
    --num-client 50 --dirichlet-alpha 0.1 --seed 42 \
    --server-gpu "${GPU}" --client-workers "${WORKERS}" \
    --load-state "${stripped}" --num-rounds 0 \
    --ft-ratios "0.01,0.05,0.1,0.2,0.5,1.0" --ft-seeds 3 \
    --ft-val-split 0.2 --ft-min-samples 50 \
    --description "ft1p_${tag}_${method}" >> "${log}" 2>&1
  echo "===== [$(date '+%F %T')] ${method}/${tag} DONE =====" | tee -a "${log}"
}

fill Epilepsy-TSTCC epi fedbyol   Epilepsy-TSTCC byol
fill Epilepsy-TSTCC epi fedu2     Epilepsy-TSTCC fedu2
fill Epilepsy-TSTCC epi orchestra Epilepsy-TSTCC orchestra
fill LSST            lsst orchestra LSST orchestra

echo "===== [$(date '+%F %T')] FILL-1PCT QUEUE DONE ====="
