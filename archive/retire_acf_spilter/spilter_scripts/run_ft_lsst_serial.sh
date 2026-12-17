#!/usr/bin/env bash
# LSST 下游微调矩阵补跑（协议 A）：FedCSL / Spilter-m4 / FedU2 训练部分
# （Spilter-m2、FedAvg 已有 2026-10-25 服务器 20 轮结果，见 data/fine_tuning_LSST.md，不重跑）
#
# 固定：K=50、R=20（快速验证口径）、α=0.1、seed=42、numEpoch=1、batch=32、lr=0.01
#       比例 {5,10,20,50,100%} × 3 采样种子（与已有 m2/FedAvg 口径一致）
# 注意：FedU2 走 ssl_runner 训练循环，不执行进程内微调块——本脚本只完成其预训练，
#       微调需另跑 load-state 补跑（见 data/fine_tuning_LSST.md 复现命令）。
#
# 用法:
#   bash scripts/run_ft_lsst_serial.sh
#   GPU=0 WORKERS=6 bash scripts/run_ft_lsst_serial.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

# 激活 CSL conda 环境（本机路径）
source /e/code_tools/miniconda3/etc/profile.d/conda.sh
conda activate CSL
PY_BIN="$(command -v python)"

GPU="${GPU:-0}"
WORKERS="${WORKERS:-6}"
RATIOS="0.05,0.1,0.2,0.5,1.0"

COMMON=(-dataset LSST --num-client 50 --num-rounds 20 \
  --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu "${GPU}" --client-workers "${WORKERS}" \
  --ft-ratios "${RATIOS}" --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50)

FAILED=0

run_one() {
  local name="$1"; shift
  local log="task_logs/ft_lsst_${name}.log"
  mkdir -p task_logs
  echo "===== [$(date '+%F %T')] start ${name} =====" | tee -a "${log}"
  if "${PY_BIN}" -u FedCSL_All.py "${COMMON[@]}" --description "ft20r_lsst_${name}" "$@" >> "${log}" 2>&1; then
    echo "===== [$(date '+%F %T')] ${name} DONE =====" | tee -a "${log}"
  else
    echo "===== [$(date '+%F %T')] ${name} FAILED (exit $?) =====" | tee -a "${log}"
    return 1
  fi
}

run_one fedcsl     --config config/configACF.yml                        || FAILED=$((FAILED + 1))
run_one spilter_m4 --config config/configSpilter.yml --spilter-top-m 4 || FAILED=$((FAILED + 1))
run_one fedu2      --config config/configFedU2.yml                     || FAILED=$((FAILED + 1))

echo "===== [$(date '+%F %T')] LSST MATRIX END: ${FAILED} failed (fedu2 微调需 load-state 补跑) ====="
exit "${FAILED}"
