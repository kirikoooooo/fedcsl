#!/usr/bin/env bash
# Formal 200-round HAR scale-loss ablation. Runs arms sequentially.
set -u

cd "$(dirname "$0")/.."
mkdir -p task_logs/har_scale_ablation

PY=/opt/conda/envs/fedcsl/bin/python
COMMON=(
  -dataset HAR
  --config config/configHARScaleBest.yml
  --num-client 10
  --num-rounds 200
  --dirichlet-alpha 0.1
  --seed 42
  --batch-size 32
  --eval-protocol svm
  --eval-every-n-rounds 200
  --eval-last-n-rounds 10
  --eval-skip-round0
)

run_arm() {
  local name="$1"
  shift
  local log="task_logs/har_scale_ablation/200r_${name}.log"
  echo "[$(date -Is)] START ${name}" | tee -a task_logs/har_scale_ablation/paper200_driver.log
  CUDA_VISIBLE_DEVICES=0 "$PY" -u FedCSL_All.py "${COMMON[@]}" \
    --description "paper200_${name}" "$@" >"$log" 2>&1
  local status=$?
  echo "[$(date -Is)] END ${name} status=${status}" | tee -a task_logs/har_scale_ablation/paper200_driver.log
}

case "${1:-all}" in
  full)
    run_arm full
    ;;
  avg)
    run_arm avg_matched --algo fedavg --disable-joint-cl --disable-joint-kd \
      --disable-scale-cl --disable-scale-kd --disable-acf \
      --loss-joint-weight 0 --loss-scale-local-weight 0 --loss-scale-global-weight 0
    ;;
  no_scale_cl)
    run_arm no_scale_cl --disable-scale-cl
    ;;
  no_scale_kd)
    run_arm no_scale_kd --disable-scale-kd
    ;;
  no_scale_all)
    run_arm no_scale_all --disable-scale-cl --disable-scale-kd \
      --loss-scale-local-weight 0 --loss-scale-global-weight 0
    ;;
  no_joint_all)
    run_arm no_joint_all --disable-joint-cl --disable-joint-kd
    ;;
  core)
    run_arm avg_matched --algo fedavg --disable-joint-cl --disable-joint-kd \
      --disable-scale-cl --disable-scale-kd --disable-acf \
      --loss-joint-weight 0 --loss-scale-local-weight 0 --loss-scale-global-weight 0
    run_arm no_scale_cl --disable-scale-cl
    run_arm no_scale_kd --disable-scale-kd
    run_arm no_scale_all --disable-scale-cl --disable-scale-kd \
      --loss-scale-local-weight 0 --loss-scale-global-weight 0
    ;;
  remaining)
    run_arm avg_matched --algo fedavg --disable-joint-cl --disable-joint-kd \
      --disable-scale-cl --disable-scale-kd --disable-acf \
      --loss-joint-weight 0 --loss-scale-local-weight 0 --loss-scale-global-weight 0
    run_arm no_scale_cl --disable-scale-cl
    run_arm no_scale_kd --disable-scale-kd
    run_arm no_scale_all --disable-scale-cl --disable-scale-kd \
      --loss-scale-local-weight 0 --loss-scale-global-weight 0
    run_arm no_joint_all --disable-joint-cl --disable-joint-kd
    ;;
  all)
    run_arm full
    run_arm avg_matched --algo fedavg --disable-joint-cl --disable-joint-kd \
      --disable-scale-cl --disable-scale-kd --disable-acf \
      --loss-joint-weight 0 --loss-scale-local-weight 0 --loss-scale-global-weight 0
    run_arm no_scale_cl --disable-scale-cl
    run_arm no_scale_kd --disable-scale-kd
    run_arm no_scale_all --disable-scale-cl --disable-scale-kd \
      --loss-scale-local-weight 0 --loss-scale-global-weight 0
    run_arm no_joint_all --disable-joint-cl --disable-joint-kd
    ;;
  *)
    echo "unknown arm: $1" >&2
    exit 2
    ;;
esac
