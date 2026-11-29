#!/usr/bin/env bash
# FedU2 / Orchestra 下游微调补跑队列（协议 A，补齐论文微调矩阵的 SSL 对照行）
#
# 组（7 组，LSST FedU2 已有，跳过）：
#   FedU2    × HAR / FaceDetection / Epilepsy-TSTCC
#   Orchestra × HAR / FaceDetection / Epilepsy-TSTCC / LSST
#
# 每组三步（与 FedBYOL/Epilepsy、FedU2/LSST 的既有流程一致）：
#   1) 20 轮预训练（K=50、α=0.1，eval 仅首尾轮 → 显著提速）
#   2) scripts/strip_ssl_ckpt.py 剥离 encoder. 前缀
#   3) load-state + num-rounds 0 走主路径进程内微调（冻结 encoder + 线性头）
#
# 比例：HAR/FaceDetection = 1/5/10/20/50/100%；Epilepsy/LSST = 5/10/20/50/100%
#
# 用法:
#   bash scripts/run_ft_fedu2_orchestra_queue.sh
#   GPU=0 WORKERS=6 bash scripts/run_ft_fedu2_orchestra_queue.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

source /e/code_tools/miniconda3/etc/profile.d/conda.sh
conda activate CSL
PY_BIN="$(command -v python)"

GPU="${GPU:-0}"
WORKERS="${WORKERS:-6}"

run_group() {
  local method="$1" cfg="$2" dataset="$3" tag="$4" ratios="$5" ckpt_dir="$6"
  local stripped="checkpoint/${ckpt_dir}/${method}_final_round_stripped.pt"
  local log="task_logs/ft_${tag}_${method}.log"
  mkdir -p task_logs

  echo "===== [$(date '+%F %T')] ${method}/${tag} step1 pretrain 20 rounds =====" | tee -a "${log}"
  "${PY_BIN}" -u FedCSL_All.py -dataset "${dataset}" --config "config/${cfg}" \
    --num-client 50 --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
    --server-gpu "${GPU}" --client-workers "${WORKERS}" \
    --eval-every-n-rounds 10000 \
    --description "ft20r_${tag}_${method}" >> "${log}" 2>&1

  echo "===== [$(date '+%F %T')] ${method}/${tag} step2 strip prefix =====" | tee -a "${log}"
  "${PY_BIN}" scripts/strip_ssl_ckpt.py \
    "checkpoint/${ckpt_dir}/"*"ft20r_${tag}_${method}"*"_model.pt" \
    "${stripped}" >> "${log}" 2>&1

  echo "===== [$(date '+%F %T')] ${method}/${tag} step3 load-state fine-tune =====" | tee -a "${log}"
  "${PY_BIN}" -u FedCSL_All.py -dataset "${dataset}" --config config/configACF.yml \
    --num-client 50 --dirichlet-alpha 0.1 --seed 42 \
    --server-gpu "${GPU}" --client-workers "${WORKERS}" \
    --load-state "${stripped}" --num-rounds 0 \
    --ft-ratios "${ratios}" --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50 \
    --description "ft20r_${tag}_${method}_ft" >> "${log}" 2>&1

  echo "===== [$(date '+%F %T')] ${method}/${tag} DONE =====" | tee -a "${log}"
}

# FedU2（LSST 已有，跳过）
run_group fedu2     configFedU2.yml      HAR               har   "0.01,0.05,0.1,0.2,0.5,1.0"  HAR
run_group fedu2     configFedU2.yml      FaceDetection     fd    "0.01,0.05,0.1,0.2,0.5,1.0"  FaceDetection
run_group fedu2     configFedU2.yml      Epilepsy-TSTCC    epi   "0.05,0.1,0.2,0.5,1.0"        Epilepsy-TSTCC

# Orchestra（4 个数据集全部缺）
run_group orchestra configOrchestra.yml  HAR               har   "0.01,0.05,0.1,0.2,0.5,1.0"  HAR
run_group orchestra configOrchestra.yml  FaceDetection     fd    "0.01,0.05,0.1,0.2,0.5,1.0"  FaceDetection
run_group orchestra configOrchestra.yml  Epilepsy-TSTCC    epi   "0.05,0.1,0.2,0.5,1.0"        Epilepsy-TSTCC
run_group orchestra configOrchestra.yml  LSST              lsst  "0.05,0.1,0.2,0.5,1.0"        LSST

echo "===== [$(date '+%F %T')] FEDU2+ORCHESTRA QUEUE ALL DONE ====="
