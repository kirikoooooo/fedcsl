#!/usr/bin/env bash
# HAR 系统效率测量（K=10、batch=32、lr=0.01，与统一显存协议一致）
set -euo pipefail
export NUM_CLIENTS=10
export BATCH_SIZE=32
export LR=0.01
export ALPHA=0.1
export GPU=0
# 脚本内部调用裸 `python`，需指向 CSL 环境（含 sklearn 等依赖）
export PATH="/e/code_tools/miniconda3/envs/CSL:$PATH"
cd "$(dirname "$0")/.."
bash scripts/system_efficiency/run_har_efficiency.sh
