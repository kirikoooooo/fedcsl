#!/usr/bin/env bash
# ssl_runner（BYOL/FedU2/Orchestra）微调表 Mem 列补测：每组 2 轮 + SSL_MEM_LOG=1。
# 测量协议与主路径一致：每客户端训练前 reset_peak_memory_stats，训练后取
# torch.cuda.max_memory_allocated，输出 [ssl-mem] round=... mean_client_peak / round_max。
# 论文 Mem 列取 round_max（客户端峰值）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

source /e/code_tools/miniconda3/etc/profile.d/conda.sh
conda activate CSL
PY_BIN="$(command -v python)"

GPU="${GPU:-0}"
WORKERS="${WORKERS:-6}"

measure() {
  local method="$1" cfg="$2" dataset="$3" tag="$4" ckpt_dir="$5"
  local log="task_logs/mem_${tag}_${method}.log"
  mkdir -p task_logs
  echo "===== [$(date '+%F %T')] measure ${method}/${tag} =====" | tee -a "${log}"
  SSL_MEM_LOG=1 "${PY_BIN}" -u FedCSL_All.py -dataset "${dataset}" \
    --config "config/${cfg}" --num-client 50 --num-rounds 2 \
    --dirichlet-alpha 0.1 --seed 42 \
    --server-gpu "${GPU}" --client-workers "${WORKERS}" \
    --eval-every-n-rounds 10000 \
    --description "mem2r_${tag}_${method}" >> "${log}" 2>&1 || true
  grep -a "ssl-mem" "${log}" | tail -2 | tee -a "${log}"
}

measure fedbyol   configBYOL.yml       Epilepsy-TSTCC  epi  Epilepsy-TSTCC
measure fedu2     configFedU2.yml      HAR             har  HAR
measure fedu2     configFedU2.yml      FaceDetection   fd   FaceDetection
measure fedu2     configFedU2.yml      Epilepsy-TSTCC  epi  Epilepsy-TSTCC
measure orchestra configOrchestra.yml  HAR             har  HAR
measure orchestra configOrchestra.yml  FaceDetection   fd   FaceDetection
measure orchestra configOrchestra.yml  Epilepsy-TSTCC  epi  Epilepsy-TSTCC
measure orchestra configOrchestra.yml  LSST            lsst LSST

echo "===== [$(date '+%F %T')] MEM MEASURE QUEUE DONE ====="
