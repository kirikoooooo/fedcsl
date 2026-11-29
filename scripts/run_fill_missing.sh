#!/usr/bin/env bash
# 补齐论文 tab:fine_tuning 的缺失数据：
#   A) 本机重跑跨机器三行（Epi-m2 / LSST-m2 / LSST-FedAvg）→ 本地 Mem + 本地全比例（含 1%）
#   B) ssl_runner 类方法显存测量（BYOL-HAR / BYOL-FD / FedU2-LSST，10 轮，SSL_MEM_LOG=1）
#   C) 其余方法的 1% 微调补跑（final-round checkpoint + --num-rounds 0，ft-only）
# 串行执行，日志在 task_logs/fill_*.log。
#
# 用法: bash scripts/run_fill_missing.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

source /e/code_tools/miniconda3/etc/profile.d/conda.sh
conda activate CSL
PY_BIN="$(command -v python)"

mkdir -p task_logs
FT="--ft-ratios 0.01,0.05,0.1,0.2,0.5,1.0 --ft-seeds 3 --ft-val-split 0.2 --ft-min-samples 50"
FAILED=0

run() {
  local name="$1"; shift
  local log="task_logs/fill_${name}.log"
  echo "===== [$(date '+%F %T')] start ${name} =====" | tee -a "${log}"
  if "$@" >> "${log}" 2>&1; then
    echo "===== [$(date '+%F %T')] ${name} DONE =====" | tee -a "${log}"
  else
    echo "===== [$(date '+%F %T')] ${name} FAILED (exit $?) =====" | tee -a "${log}"
    return 1
  fi
}

COMMON_E=(-dataset Epilepsy-TSTCC --num-client 50 --dirichlet-alpha 0.1 --seed 42 --server-gpu 0 --client-workers 6)
COMMON_L=(-dataset LSST --num-client 50 --dirichlet-alpha 0.1 --seed 42 --server-gpu 0 --client-workers 6)

# ── A) 跨机器三行本机重跑（20 轮 + 微调含 1%）──
run epi_m2  "${PY_BIN}" -u FedCSL_All.py "${COMMON_E[@]}" --num-rounds 20 \
  --config config/configSpilter.yml --spilter-top-m 2 ${FT} \
  --description ft20r_epi_spilter_m2_local || FAILED=$((FAILED + 1))
run lsst_m2 "${PY_BIN}" -u FedCSL_All.py "${COMMON_L[@]}" --num-rounds 20 \
  --config config/configSpilter.yml --spilter-top-m 2 ${FT} \
  --description ft20r_lsst_spilter_m2_local || FAILED=$((FAILED + 1))
run lsst_fedavg "${PY_BIN}" -u FedCSL_All.py "${COMMON_L[@]}" --num-rounds 20 \
  --config config/configAVG_FT20.yml --num-client 50 ${FT} \
  --description ft20r_lsst_fedavg_local || FAILED=$((FAILED + 1))

# ── B) ssl_runner 显存测量（10 轮，不跑微调，端点 eval）──
run mem_byol_har env SSL_MEM_LOG=1 "${PY_BIN}" -u FedCSL_All.py \
  -dataset HAR --config config/configBYOL.yml \
  --num-rounds 10 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 6 --eval-every-n-rounds 1000 \
  --description mem10r_har_byol || FAILED=$((FAILED + 1))
run mem_byol_fd env SSL_MEM_LOG=1 "${PY_BIN}" -u FedCSL_All.py \
  -dataset FaceDetection --config config/configBYOL.yml \
  --num-rounds 10 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 4 --eval-every-n-rounds 1000 \
  --description mem10r_fd_byol || FAILED=$((FAILED + 1))
run mem_fedu2_lsst env SSL_MEM_LOG=1 "${PY_BIN}" -u FedCSL_All.py \
  -dataset LSST --config config/configFedU2.yml \
  --num-rounds 10 --dirichlet-alpha 0.1 --seed 42 \
  --server-gpu 0 --client-workers 6 --eval-every-n-rounds 1000 \
  --description mem10r_lsst_fedu2 || FAILED=$((FAILED + 1))

# ── C) 1% 微调补跑（ft-only，final-round checkpoint）──
ft_only() {  # $1=name $2=dataset $3=config $4=checkpoint
  local name="$1" ds="$2" cfg="$3" ckpt="$4"
  run "$1" "${PY_BIN}" -u FedCSL_All.py -dataset "${ds}" --config "${cfg}" \
    --load-state "${ckpt}" --num-rounds 0 \
    --dirichlet-alpha 0.1 --seed 42 --server-gpu 0 --client-workers 6 \
    ${FT} --description "ft1p_${name}" || FAILED=$((FAILED + 1))
}

E_CK="checkpoint/Epilepsy-TSTCC"
ft_only epi_fedcsl Epilepsy-TSTCC config/configACF.yml    "$E_CK/"*ft20r_epi_fedcsl*_final_round.pt
ft_only epi_m4     Epilepsy-TSTCC config/configSpilter.yml "$E_CK/"*ft20r_epi_spilter_m4*_final_round.pt
ft_only epi_fedavg Epilepsy-TSTCC config/configAVG_FT20.yml "$E_CK/"*ft20r_epi_fedavg*_final_round.pt
ft_only epi_milp45 Epilepsy-TSTCC config/configACF.yml    "$E_CK/"*ft20r_epi_milp_b45*_final_round.pt
ft_only epi_milp91 Epilepsy-TSTCC config/configACF.yml    "$E_CK/"*ft20r_epi_milp_b91*_final_round.pt

L_CK="checkpoint/LSST"
ft_only lsst_fedcsl LSST config/configACF.yml    "$L_CK/"*ft20r_lsst_fedcsl*_final_round.pt
ft_only lsst_m4     LSST config/configSpilter.yml "$L_CK/"*ft20r_lsst_spilter_m4*_final_round.pt
ft_only lsst_fedu2  LSST config/configACF.yml    "$L_CK/fedu2_final_round_stripped.pt"
ft_only lsst_milp26 LSST config/configACF.yml    "$L_CK/"*ft20r_lsst_milp_b26*_final_round.pt
ft_only lsst_milp52 LSST config/configACF.yml    "$L_CK/"*ft20r_lsst_milp_b52*_final_round.pt

echo "===== [$(date '+%F %T')] FILL-MISSING END: ${FAILED} failed ====="
exit "${FAILED}"
