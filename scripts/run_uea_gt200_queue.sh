#!/usr/bin/env bash
set -u -o pipefail

ROOT="/root/rivermind-data/fedcsl"
PY="/opt/conda/envs/fedcsl/bin/python"
LOG_DIR="$ROOT/task_logs/uea_gt200_shapelet_prune_20261220"
MAIN_OUT="$ROOT/result/uea_gt200_shapelet_prune"
SMOKE_OUT="$ROOT/result/uea_gt200_shapelet_prune_smoke"

mkdir -p "$LOG_DIR" "$MAIN_OUT"
echo $$ > "$LOG_DIR/launcher.pid"

LAUNCH_LOG="$LOG_DIR/launcher.log"
QUEUE_LOG="$LOG_DIR/queue.log"
SMOKE_LOG="$LOG_DIR/smoke.log"
ln -sfn "$QUEUE_LOG" "$MAIN_OUT/queue.log"

log() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$LAUNCH_LOG"
}

wait_done() {
  local name="$1"
  local done_marker="$2"
  local failed_marker="$3"
  while [ ! -f "$done_marker" ]; do
    if [ -f "$failed_marker" ]; then
      log "ABORT $name failed: $(head -c 500 "$failed_marker" 2>/dev/null || true)"
      exit 1
    fi
    log "WAITING $name: $done_marker"
    sleep 60
  done
  log "READY $name"
}

log "launcher started pid=$$"
wait_done "demo5_knapsack" \
  "$ROOT/result/demo5_shapelet_knapsack/DONE" \
  "$ROOT/result/demo5_shapelet_knapsack/FAILED"
wait_done "demo5_scalar" \
  "$ROOT/result/demo5_scalar_prune_compare/DONE" \
  "$ROOT/result/demo5_scalar_prune_compare/FAILED"

log "START smoke"
"$PY" -u "$ROOT/scripts/run_uea_gt200_shapelet_prune.py" \
  --smoke-test \
  --datasets Heartbeat \
  --methods fedavg \
  --prune-methods magnitude \
  >> "$SMOKE_LOG" 2>&1
smoke_rc=$?
if [ "$smoke_rc" -ne 0 ] || [ ! -f "$SMOKE_OUT/DONE" ]; then
  log "ABORT smoke failed rc=$smoke_rc"
  exit 1
fi
log "SMOKE OK"

log "START main queue"
"$PY" -u "$ROOT/scripts/run_uea_gt200_shapelet_prune.py" \
  --wait-for-reference \
  >> "$QUEUE_LOG" 2>&1
main_rc=$?
if [ "$main_rc" -eq 0 ]; then
  log "MAIN DONE"
else
  log "MAIN FAILED rc=$main_rc"
fi
exit "$main_rc"
