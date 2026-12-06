#!/usr/bin/env bash
# Finish the UEA30 full-label screen, then run the paired 1%-label screen.
# This scheduler is intentionally serial for the memory-heavy catch-up cells;
# the 1% stage uses three independent shards once all checkpoints are ready.
set -u

cd "$(dirname "$0")/.."
LOG_DIR=task_logs/uea30_heterogeneity
FT_LOG_DIR=task_logs/uea30_ft1pct
PY=/opt/conda/envs/fedcsl/bin/python
mkdir -p "${LOG_DIR}" "${FT_LOG_DIR}"

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "${FT_LOG_DIR}/orchestrator.log"
}

wait_terminal_marker() {
  local stem="$1"
  while [[ ! -f "${LOG_DIR}/${stem}.done" && ! -f "${LOG_DIR}/${stem}.failed" ]]; do
    sleep 60
  done
  if [[ -f "${LOG_DIR}/${stem}.done" ]]; then
    log "finished ${stem}"
  else
    log "FAILED ${stem}; continuing so other cells are not blocked"
  fi
}

log "waiting for the active FaceDetection/PEMS-SF catch-up cells"
wait_terminal_marker "face_20r_FaceDetection_a0.1"
wait_terminal_marker "face_20r_FaceDetection_a10.0"
wait_terminal_marker "pems_20r_PEMS-SF_a0.1"
wait_terminal_marker "pems_20r_PEMS-SF_a10.0"

log "waiting for DuckDuckGeese batch=16 cells (tag=slow)"
wait_terminal_marker "slow_20r_DuckDuckGeese_a0.1"
wait_terminal_marker "slow_20r_DuckDuckGeese_a10.0"

log "waiting for MotorImagery batch=16 cells (tag=slow)"
wait_terminal_marker "slow_20r_MotorImagery_a0.1"
wait_terminal_marker "slow_20r_MotorImagery_a10.0"

log "re-running any incomplete DuckDuckGeese / MotorImagery catch-up cells"
DATASETS='DuckDuckGeese MotorImagery' TAG=slow BATCH_SIZE=16 \
  bash scripts/run_uea30_catchup_20r.sh \
  2>&1 | tee -a "${FT_LOG_DIR}/orchestrator.log"

log "waiting for the original 20-round shards to finish"
while pgrep -f 'scripts/run_uea30_heterogeneity_20r.sh' >/dev/null; do
  sleep 60
done

EIGEN_TAG="${EIGEN_TAG:-early}"
log "waiting for EigenWorms batch=1 cells (tag=${EIGEN_TAG})"
wait_terminal_marker "${EIGEN_TAG}_20r_EigenWorms_a0.1"
wait_terminal_marker "${EIGEN_TAG}_20r_EigenWorms_a10.0"
if [[ ! -f "${LOG_DIR}/${EIGEN_TAG}_20r_EigenWorms_a0.1.done" || \
      ! -f "${LOG_DIR}/${EIGEN_TAG}_20r_EigenWorms_a10.0.done" ]]; then
  log "retrying incomplete EigenWorms cells with batch=1 + gradient checkpoint"
  DATASETS='EigenWorms' TAG="${EIGEN_TAG}" BATCH_SIZE=1 \
    bash scripts/run_uea30_catchup_20r.sh \
    2>&1 | tee -a "${FT_LOG_DIR}/orchestrator.log"
fi

read_full_count() {
  "${PY}" - <<'PY'
import json
from pathlib import Path
path = Path('task_logs/uea30_heterogeneity/summary.json')
print(len(json.loads(path.read_text())) if path.exists() else 0)
PY
}

log "waiting until all 30 full-label datasets have valid final-round logs"
FULL_COUNT=0
for _ in $(seq 1 288); do
  "${PY}" scripts/aggregate_uea30_heterogeneity.py \
    >>"${FT_LOG_DIR}/orchestrator.log" 2>&1
  FULL_COUNT=$(read_full_count)
  log "full-label datasets completed: ${FULL_COUNT}/30"
  [[ "${FULL_COUNT}" -ge 30 ]] && break
  sleep 300
done
log "full-label datasets completed: ${FULL_COUNT}/30"
if [[ "${FULL_COUNT}" -lt 30 ]]; then
  log "not launching 1% until all 30 full-label datasets are available"
  exit 2
fi

log "starting three 1% downstream-label shards (expected wall time about 30-60 min)"
pids=()
for shard in 0 1 2; do
  SHARD_INDEX="${shard}" SHARD_COUNT=3 \
    bash scripts/run_uea30_ft1pct.sh \
    >"${FT_LOG_DIR}/outer_shard${shard}.log" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
log "1% shards finished with aggregate status=${status}"

log "aggregating the paired full-label vs 1%-label table"
"${PY}" scripts/aggregate_uea30_ft1pct.py \
  >>"${FT_LOG_DIR}/orchestrator.log" 2>&1
log "done"
