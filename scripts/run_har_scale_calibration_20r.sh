#!/usr/bin/env bash
# Quick calibration only. Paper conclusions must use the 200-round runner.
set -u

cd "$(dirname "$0")/.."
mkdir -p task_logs/har_scale_ablation

PY=/opt/conda/envs/fedcsl/bin/python
COMMON=(
  -dataset HAR
  --config config/configACF.yml
  --num-client 10
  --num-rounds 20
  --dirichlet-alpha 0.1
  --seed 42
  --batch-size 32
  --eval-protocol svm
  --eval-every-n-rounds 20
  --eval-last-n-rounds 10
  --eval-skip-round0
)

run_case() {
  local name="$1" base="$2" joint="$3" scale_local="$4" scale_global="$5" gamma="$6"
  local log="task_logs/har_scale_ablation/20r_${name}.log"
  echo "[$(date -Is)] START ${name}" | tee -a task_logs/har_scale_ablation/calibration_driver.log
  CUDA_VISIBLE_DEVICES=0 "$PY" -u FedCSL_All.py "${COMMON[@]}" \
    --description "cal20_${name}" \
    --loss-base-weight "$base" \
    --loss-joint-weight "$joint" \
    --loss-scale-local-weight "$scale_local" \
    --loss-scale-global-weight "$scale_global" \
    --gamma "$gamma" \
    >"$log" 2>&1
  local status=$?
  echo "[$(date -Is)] END ${name} status=${status}" | tee -a task_logs/har_scale_ablation/calibration_driver.log
  return 0
}

run_case control_w1_s1 1.0 1.0 1.0 1.0 0.5
run_case s10_j1 1.0 1.0 0.10 0.10 0.5
run_case s04_j05 1.0 0.5 0.04 0.02 0.5
run_case s02_j05 1.0 0.5 0.02 0.01 0.5
run_case s04_j1_g07 1.0 1.0 0.04 0.02 0.7
run_case s10_j05_g03 1.0 0.5 0.10 0.05 0.3

echo "[$(date -Is)] ALL DONE" | tee -a task_logs/har_scale_ablation/calibration_driver.log
