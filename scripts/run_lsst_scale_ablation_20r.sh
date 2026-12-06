#!/usr/bin/env bash
# Fast 20-round verification for the LSST scale-loss module ablation.
set -u

cd "$(dirname "$0")/.."
mkdir -p task_logs/lsst_scale_ablation

PY=/opt/conda/envs/fedcsl/bin/python
COMMON=(
  -dataset LSST
  --config config/configLSSTScaleAblation.yml
  --num-client 10
  --num-rounds 20
  --dirichlet-alpha 0.1
  --seed 42
  --batch-size 32
  --server-gpu 0
  --client-gpus 0
  --client-workers 1
  --eval-protocol svm
  --eval-every-n-rounds 20
  --eval-last-n-rounds 10
  --eval-skip-round0
)

run_arm() {
  local name="$1"
  shift
  local log="task_logs/lsst_scale_ablation/20r_ablation_${name}.log"
  echo "[$(date -Is)] START ${name}" | tee -a task_logs/lsst_scale_ablation/ablation20_driver.log
  CUDA_VISIBLE_DEVICES=0 "$PY" -u FedCSL_All.py "${COMMON[@]}" \
    --description "lsst_ablation20_${name}" "$@" >"$log" 2>&1
  local status=$?
  echo "[$(date -Is)] END ${name} status=${status}" | tee -a task_logs/lsst_scale_ablation/ablation20_driver.log
}

run_arm full
run_arm no_scale_cl --disable-scale-cl
run_arm no_scale_kd --disable-scale-kd
run_arm no_scale_all --disable-scale-cl --disable-scale-kd \
  --loss-scale-local-weight 0 --loss-scale-global-weight 0
run_arm no_joint_all --disable-joint-cl --disable-joint-kd
run_arm avg_matched --algo fedavg --disable-joint-cl --disable-joint-kd \
  --disable-scale-cl --disable-scale-kd --disable-acf \
  --loss-joint-weight 0 --loss-scale-local-weight 0 --loss-scale-global-weight 0

echo "[$(date -Is)] ALL DONE" | tee -a task_logs/lsst_scale_ablation/ablation20_driver.log
