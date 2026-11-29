#!/usr/bin/env bash
# LSST Spilter m1/m2 × 6 α 补跑队列（主矩阵口径：K=10、200 轮）。
# 用法: PY_BIN=/e/code_tools/miniconda3/envs/CSL/python.exe bash scripts/run_lsst_m1m2_queue.sh
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
cd "${ROOT}"

PY_BIN="${PY_BIN:-python3}"

for M in 1 2; do
  for A in 0.05 0.1 0.3 0.5 1.0 10.0; do
    echo "===== [$(date +%H:%M:%S)] LSST spilter m${M} alpha=${A} ====="
    PY_BIN="${PY_BIN}" DATASET=LSST DIR_ALPHA="${A}" \
      CONFIG="config/configSpilter_LSST_m${M}.yml" \
      DESC="LSST_spilter_m${M}_topm_dir${A}" \
      bash scripts/spilter_har.sh || echo "[FAILED] m${M} alpha=${A}"
  done
done
echo "===== LSST QUEUE DONE ====="
