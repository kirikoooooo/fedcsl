#!/usr/bin/env bash
# Epilepsy-TSTCC 下游微调矩阵补跑（协议 A）：FedCSL / Spilter-m4 / FedAvg
# （Spilter-m2 已有 2026-10-24 服务器 20 轮结果，见 data/fine_tuning_Epilepsy.md，不重跑）
#
# 固定：K=50、R=20（快速验证口径，与已有 m2 结果一致）、α=0.1、seed=42、
#       numEpoch=1、batch=32、lr=0.01；比例 {5,10,20,50,100%}（无 1% 档）× 3 采样种子
# 串行执行，每方法日志写入 task_logs/ft_epi_<method>.log，结果 txt 在 result/Epilepsy-TSTCC/。
#
# 用法:
#   bash scripts/run_ft_epilepsy_serial.sh
#   GPU=0 WORKERS=6 bash scripts/run_ft_epilepsy_serial.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

# 激活 CSL conda 环境（本机路径）
source /e/code_tools/miniconda3/etc/profile.d/conda.sh
conda activate CSL
PY_BIN="$(command -v python)"

# 前置检查
if ! grep -q "ft-ablation" FedCSL_All.py; then
  echo "[ERROR] FedCSL_All.py 缺少 ft-ablation 代码" >&2
  exit 1
fi
[ -f Epilepsy/train.pt ] && [ -f Epilepsy/test.pt ] || {
  echo "[ERROR] 缺少 ./Epilepsy/train.pt 或 ./Epilepsy/test.pt" >&2
  exit 1
}

GPU="${GPU:-0}"
WORKERS="${WORKERS:-6}"
RATIOS="0.05,0.1,0.2,0.5,1.0"

COMMON=(-dataset Epilepsy-TSTCC --num-client 50 --num-rounds 20 \
  --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu "${GPU}" --client-workers "${WORKERS}" \
  --ft-ratios "${RATIOS}" --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50)

FAILED=0

run_one() {
  local name="$1"; shift
  local log="task_logs/ft_epi_${name}.log"
  mkdir -p task_logs
  echo "===== [$(date '+%F %T')] start ${name} =====" | tee -a "${log}"
  if "${PY_BIN}" -u FedCSL_All.py "${COMMON[@]}" --description "ft20r_epi_${name}" "$@" >> "${log}" 2>&1; then
    echo "===== [$(date '+%F %T')] ${name} DONE =====" | tee -a "${log}"
  else
    echo "===== [$(date '+%F %T')] ${name} FAILED (exit $?) =====" | tee -a "${log}"
    return 1
  fi
}

run_one fedcsl     --config config/configACF.yml                            || FAILED=$((FAILED + 1))
run_one spilter_m4 --config config/configSpilter.yml --spilter-top-m 4     || FAILED=$((FAILED + 1))
run_one fedavg     --config config/configAVG_FT20.yml --num-client 50      || FAILED=$((FAILED + 1))

echo "===== [$(date '+%F %T')] EPI MATRIX END: ${FAILED} failed ====="
exit "${FAILED}"
