#!/usr/bin/env bash
# FaceDetection 下游微调主矩阵（协议 A）：5 方法 × 20 轮预训练 + 进程内微调消融（6比例×3种子）。
#
# 方法：FedCSL(configACF) / Spilter-m2 / Spilter-m4 / FedAvg(configAVG_FT20) / FedBYOL
# 固定：K=50、R=20、α=0.1、seed=42、numEpoch=1、batch=32、lr=0.01
# 微调：冻结 encoder + 线性头，比例 {1,5,10,20,50,100%} × 3 采样种子，last-round checkpoint 口径
# 串行执行，每方法日志写入 task_logs/ft_fd_<method>.log，结果 txt 在 result/FaceDetection/。
# 注意：FedBYOL 走 ssl_runner 训练循环不执行进程内微调块，需 load-state 补跑（见 run_ft_fd_byol_ft.sh）。
#
# 用法:
#   bash scripts/run_ft_fd_matrix.sh
#   GPU=0 WORKERS=6 bash scripts/run_ft_fd_matrix.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

# 激活 CSL conda 环境（本机路径）
source /e/code_tools/miniconda3/etc/profile.d/conda.sh
conda activate CSL
PY_BIN="$(command -v python)"

GPU="${GPU:-0}"
WORKERS="${WORKERS:-6}"
RATIOS="0.01,0.05,0.1,0.2,0.5,1.0"
# 每轮 SVM eval 在 FaceDetection 上极慢（~239s/轮，144 通道），
# 默认只 eval round 0 与最后一轮（_should_eval_at_round 保证端点必 eval），
# 下游微调消融不受影响（训练结束后进程内执行）。
EVAL_INTERVAL="${EVAL_INTERVAL:-1000}"

COMMON=(-dataset FaceDetection --dirichlet-alpha 0.1 --seed 42 --num-rounds 20 \
  --server-gpu "${GPU}" --client-workers "${WORKERS}" \
  --eval-every-n-rounds "${EVAL_INTERVAL}" \
  --ft-ratios "${RATIOS}" --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50)

FAILED=0

run_one() {
  local name="$1"; shift
  local log="task_logs/ft_fd_${name}.log"
  mkdir -p task_logs
  echo "===== [$(date '+%F %T')] start ${name} =====" | tee -a "${log}"
  if "${PY_BIN}" -u FedCSL_All.py "${COMMON[@]}" --description "ft20r_fd_${name}" "$@" >> "${log}" 2>&1; then
    echo "===== [$(date '+%F %T')] ${name} DONE =====" | tee -a "${log}"
  else
    echo "===== [$(date '+%F %T')] ${name} FAILED (exit $?) =====" | tee -a "${log}"
    return 1
  fi
}

run_one fedcsl     --config config/configACF.yml                          || FAILED=$((FAILED + 1))
run_one spilter_m2 --config config/configSpilter.yml --spilter-top-m 2   || FAILED=$((FAILED + 1))
run_one spilter_m4 --config config/configSpilter.yml --spilter-top-m 4   || FAILED=$((FAILED + 1))
run_one fedavg     --config config/configAVG_FT20.yml --num-client 50    || FAILED=$((FAILED + 1))
run_one fedbyol    --config config/configBYOL.yml                         || FAILED=$((FAILED + 1))

echo "===== [$(date '+%F %T')] MATRIX END: ${FAILED} failed ====="
exit "${FAILED}"
