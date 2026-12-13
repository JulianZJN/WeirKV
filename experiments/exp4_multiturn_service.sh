#!/usr/bin/env bash
# Experiment 4: Open-arrival four-turn agent service (Fig. 11).
# Pass EXTRA_FLAGS="--enable-gpu" on a 2x 24GB GPU host to run live 4-turn session blocks.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
OUT_DIR="${OUT_DIR:-runs/exp4_service}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

echo "[1/2] Confirming offline rule selects k=3 session slots on Qwen3-8B:"
python3 -m weirkv.cli decide \
  --profile artifacts/stream/theta_stream.csv \
  --burst 8 \
  --candidates 2,3,4,6

echo "[2/2] Running open-arrival four-turn service benchmark (High load, 12.4s inter-arrival):"
python3 -m weirkv.runtime.bench_service \
  --model "${MODEL}" \
  --sessions-per-block 16 \
  --inter-arrival-s 12.4 \
  --configs weirkv_k3,copy_first_4,no_lock_8 \
  --output "${OUT_DIR}/multiturn_high.json" \
  ${EXTRA_FLAGS}
