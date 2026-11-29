#!/usr/bin/env bash
# Epilepsy-TSTCC FedBYOL 微调补跑（协议 A，补齐论文微调表 Epilepsy 缺的 FedBYOL 行）
#
# 两步（与 HAR FedBYOL 流程一致）：
#   1) BYOL 预训练 20 轮（K=50, α=0.1）→ checkpoint/Epilepsy-TSTCC/byol_final_round_stripped.pt
#   2) load-state + num-rounds 0 走主路径补跑进程内微调
#      （5 比例 {5,10,20,50,100%} × 3 采样种子，--ft-val-split 0.2 --ft-min-samples 50，
#       与 Epilepsy 其他方法口径一致；无 1% 档）
#
# 用法:
#   bash scripts/run_ft_epilepsy_byol.sh
#   GPU=0 WORKERS=6 bash scripts/run_ft_epilepsy_byol.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

# 激活 CSL conda 环境（本机路径）
source /e/code_tools/miniconda3/etc/profile.d/conda.sh
conda activate CSL
PY_BIN="$(command -v python)"

[ -f Epilepsy/train.pt ] && [ -f Epilepsy/test.pt ] || {
  echo "[ERROR] 缺少 ./Epilepsy/train.pt 或 ./Epilepsy/test.pt" >&2
  exit 1
}

GPU="${GPU:-0}"
WORKERS="${WORKERS:-6}"

COMMON=(-dataset Epilepsy-TSTCC --num-client 50 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu "${GPU}" --client-workers "${WORKERS}")

mkdir -p task_logs

echo "===== [$(date '+%F %T')] step 1/2: BYOL pretrain (20 rounds) =====" | tee -a task_logs/ft_epi_fedbyol.log
"${PY_BIN}" -u FedCSL_All.py "${COMMON[@]}" --config config/configBYOL.yml \
  --num-rounds 20 --description "ft20r_epi_fedbyol" \
  >> task_logs/ft_epi_fedbyol.log 2>&1

echo "===== [$(date '+%F %T')] step 2/2: BYOL fine-tune (load-state) =====" | tee -a task_logs/ft_epi_fedbyol_ft.log
"${PY_BIN}" -u FedCSL_All.py "${COMMON[@]}" --config config/configACF.yml \
  --load-state checkpoint/Epilepsy-TSTCC/byol_final_round_stripped.pt --num-rounds 0 \
  --ft-ratios 0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50 \
  --description "ft20r_epi_fedbyol_ft" \
  >> task_logs/ft_epi_fedbyol_ft.log 2>&1

echo "===== [$(date '+%F %T')] EPILEPSY FEDBYOL DONE =====" | tee -a task_logs/ft_epi_fedbyol_ft.log
