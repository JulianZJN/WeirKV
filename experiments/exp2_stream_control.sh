#!/usr/bin/env bash
# Experiment 2: Explicit recovery control on the stream-per-request runtime (Table III & Fig. 7).
# Pass EXTRA_FLAGS="--enable-gpu" on a 2x 24GB GPU host to run live paired trials.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
OUT_DIR="${OUT_DIR:-runs/exp2_stream}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

echo "[1/2] Confirming offline rule selects k=3 for the stream-per-request runtime:"
python3 -m weirkv.cli decide \
  --profile artifacts/stream/theta_stream.csv \
  --burst 8 \
  --candidates 2,3,4,6

echo "[2/2] Running paired stream-per-request control benchmark (Table III):"
python3 -m weirkv.runtime.bench_stream \
  --model "${MODEL}" \
  --num-contexts 2 \
  --context-len 16634 \
  --arrival-offsets 0.0,5.0,20.0 \
  --designs no_limit,weirkv_k3 \
  --output "${OUT_DIR}/stream_control.json" \
  ${EXTRA_FLAGS}
