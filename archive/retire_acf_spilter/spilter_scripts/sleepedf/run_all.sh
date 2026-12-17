#!/usr/bin/env bash
# Launch the complete SleepEDF missing-experiment queue sequentially on one GPU.
# Stage 1 (short): downstream label-efficiency matrix.
# Stage 2 (long):  Dirichlet-alpha main matrix.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

LOG_DIR="task_logs/sleepedf"
mkdir -p "${LOG_DIR}"
QUEUE_LOG="${LOG_DIR}/queue.log"
FT_WORKERS="${FT_WORKERS:-1}"
ALPHA_WORKERS="${ALPHA_WORKERS:-4}"
RUN_ALPHA="${RUN_ALPHA:-0}"

echo "===== [$(date '+%F %T')] QUEUE START =====" | tee -a "${QUEUE_LOG}"
WORKERS="${FT_WORKERS}" bash scripts/sleepedf/run_ft_matrix.sh 2>&1 | tee -a "${QUEUE_LOG}"
echo "===== [$(date '+%F %T')] FT stage finished; starting alpha stage =====" | tee -a "${QUEUE_LOG}"
RUN_ALPHA="${RUN_ALPHA}" WORKERS="${ALPHA_WORKERS}" bash scripts/sleepedf/run_alpha_matrix.sh 2>&1 | tee -a "${QUEUE_LOG}"
echo "===== [$(date '+%F %T')] QUEUE END =====" | tee -a "${QUEUE_LOG}"
