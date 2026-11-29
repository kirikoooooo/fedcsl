#!/usr/bin/env bash
# HAR MILP 显存预算分配微调实验（论文 §4.7 unified MILP，scipy/HiGHS 求解）：
# 显存预算 B ∈ {195, 390}MB = 全尺度标定显存（780.7MB）的 1/4 与 1/2。
# 每个预算档：20 轮预训练（每轮 server 解一次 MILP 分配尺度）+ 进程内微调消融（6比例×3种子）。
#
# 固定：K=50、α=0.1、seed=42、numEpoch=1、batch=32、lr=0.01
# MILP 参数：strength=0.5（coverage 软约束）、communication_penalty=0.1（config 默认）
# 显存成本 g_r 来自自动标定缓存 data/scale_memory/HAR_scale_memory.json
#
# 用法:
#   bash scripts/run_ft_har_milp.sh                 # 默认 195,390
#   BUDGETS="195,390" GPU=0 bash scripts/run_ft_har_milp.sh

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
IFS=',' read -ra BUDGETS_ARR <<< "${BUDGETS:-195,390}"

FAILED=0

for B in "${BUDGETS_ARR[@]}"; do
  b="$(echo "$B" | xargs)"
  tag="b${b}"
  log="task_logs/ft_har_milp_${tag}.log"
  mkdir -p task_logs
  echo "===== [$(date '+%F %T')] start MILP budget=${b} =====" | tee -a "${log}"
  if "${PY_BIN}" -u FedCSL_All.py -dataset HAR \
      --config config/configSpilter.yml \
      --spilter-knapsack --spilter-memory-budget "${b}" \
      --num-rounds 20 --dirichlet-alpha 0.1 --seed 42 \
      --server-gpu "${GPU}" --client-workers "${WORKERS}" \
      --ft-ratios "${RATIOS}" --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50 \
      --description "ft20r_har_milp_${tag}" >> "${log}" 2>&1; then
    echo "===== [$(date '+%F %T')] MILP budget=${b} DONE =====" | tee -a "${log}"
  else
    echo "===== [$(date '+%F %T')] MILP budget=${b} FAILED (exit $?) =====" | tee -a "${log}"
    FAILED=$((FAILED + 1))
  fi
done

echo "===== [$(date '+%F %T')] MILP MATRIX END: ${FAILED} failed ====="
exit "${FAILED}"
