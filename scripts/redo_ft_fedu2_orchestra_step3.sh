#!/usr/bin/env bash
# 重做 FedU2/Orchestra 微调 step2(strip)+step3(load-state ft)。
# 背景：初版 strip_ssl_ckpt.py 的"过半才剥"启发式错误，7 组 step-3 全部加载 0 键
# （静默回落 seed-42 随机模型，FedU2 与 Orchestra 结果逐位相同）。预训练 checkpoint 有效，无需重训。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

source /e/code_tools/miniconda3/etc/profile.d/conda.sh
conda activate CSL
PY_BIN="$(command -v python)"

GPU="${GPU:-0}"
WORKERS="${WORKERS:-6}"

redo() {
  local method="$1" dataset="$2" tag="$3" ratios="$4" ckpt_dir="$5"
  local stripped="checkpoint/${ckpt_dir}/${method}_final_round_stripped.pt"
  local log="task_logs/ft_${tag}_${method}.log"

  echo "===== [$(date '+%F %T')] ${method}/${tag} REDO strip =====" | tee -a "${log}"
  "${PY_BIN}" scripts/strip_ssl_ckpt.py \
    "checkpoint/${ckpt_dir}/"*"ft20r_${tag}_${method}"*"_model.pt" \
    "${stripped}" >> "${log}" 2>&1

  echo "===== [$(date '+%F %T')] ${method}/${tag} REDO load-state fine-tune =====" | tee -a "${log}"
  "${PY_BIN}" -u FedCSL_All.py -dataset "${dataset}" --config config/configACF.yml \
    --num-client 50 --dirichlet-alpha 0.1 --seed 42 \
    --server-gpu "${GPU}" --client-workers "${WORKERS}" \
    --load-state "${stripped}" --num-rounds 0 \
    --ft-ratios "${ratios}" --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50 \
    --description "ft20r_${tag}_${method}_ft" >> "${log}" 2>&1

  echo "===== [$(date '+%F %T')] ${method}/${tag} REDO DONE =====" | tee -a "${log}"
}

redo fedu2     HAR               har   "0.01,0.05,0.1,0.2,0.5,1.0"  HAR
redo fedu2     FaceDetection     fd    "0.01,0.05,0.1,0.2,0.5,1.0"  FaceDetection
redo fedu2     Epilepsy-TSTCC    epi   "0.05,0.1,0.2,0.5,1.0"        Epilepsy-TSTCC
redo orchestra HAR               har   "0.01,0.05,0.1,0.2,0.5,1.0"  HAR
redo orchestra FaceDetection     fd    "0.01,0.05,0.1,0.2,0.5,1.0"  FaceDetection
redo orchestra Epilepsy-TSTCC    epi   "0.05,0.1,0.2,0.5,1.0"        Epilepsy-TSTCC
redo orchestra LSST              lsst  "0.05,0.1,0.2,0.5,1.0"        LSST

echo "===== [$(date '+%F %T')] REDO QUEUE ALL DONE ====="
