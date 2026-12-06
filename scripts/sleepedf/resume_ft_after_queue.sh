#!/usr/bin/env bash
# Wait for the active SleepEDF queue, then fill any fine-tune cells that were
# skipped/failed. Reuses existing SSL pretrain checkpoints via run_ft_matrix.sh.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

WAIT_PID="${1:-28663}"
mkdir -p task_logs/sleepedf

echo "===== [$(date '+%F %T')] RESUME WATCHER START (waiting pid=${WAIT_PID}) ====="
while kill -0 "${WAIT_PID}" 2>/dev/null; do
  sleep 30
done
echo "===== [$(date '+%F %T')] ORIGINAL QUEUE EXITED; resuming missing FT cells ====="
env WORKERS="${WORKERS:-4}" bash scripts/sleepedf/run_ft_matrix.sh
rc=$?
echo "===== [$(date '+%F %T')] RESUME WATCHER END rc=${rc} ====="
exit "${rc}"
