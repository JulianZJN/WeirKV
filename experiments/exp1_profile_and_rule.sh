#!/usr/bin/env bash
# Experiment 1: Offline step-time profiling theta(b) and closed-form concurrency limit selection.
# Reproduces Fig. 7(a) (stream-per-request) and Table IV offline predictions (vLLM).
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
OUT_DIR="${OUT_DIR:-runs/exp1_profiles}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}" # pass EXTRA_FLAGS="--enable-gpu" on GPU hosts

echo "[1/3] Stream-per-request offline step-time sweep (2x GPU BF16)..."
python3 -m weirkv.cli profile stream \
  --model "${MODEL}" \
  --context-len 16634 \
  --retained-ratio 0.75 \
  --concurrencies 1,2,3,4,6,8 \
  --repeats 5 \
  --output "${OUT_DIR}/stream" \
  ${EXTRA_FLAGS}

echo "[2/3] vLLM offline step-time sweep (TP=2, 16.6K & 32.8K)..."
python3 -m weirkv.cli profile vllm \
  --model "${MODEL}" \
  --tp 2 \
  --lengths 16634,32768 \
  --batches 1,2,4,8 \
  --repeats 3 \
  --output "${OUT_DIR}/vllm_tp2" \
  ${EXTRA_FLAGS}

echo "[3/3] Verify offline concurrency rule against bundled paper profiles..."
python3 -m weirkv.cli verify-paper
