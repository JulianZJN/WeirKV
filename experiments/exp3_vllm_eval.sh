#!/usr/bin/env bash
# Experiment 3: vLLM Proposition 1 verification (Table IV) and recovery overhead (Table V & Fig. 8).
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
TP="${TP:-2}"
OUT_DIR="${OUT_DIR:-runs/exp3_vllm}"
EXTRA_FLAGS="${EXTRA_FLAGS:-}" # pass EXTRA_FLAGS="--enable-gpu" on GPU hosts

echo "[1/2] Synchronous burst validation of Proposition 1 (Table IV)..."
python3 -m weirkv.vllm.bench_synchronous \
  --model "${MODEL}" \
  --tp "${TP}" \
  --context-len 16634 \
  --burst-size 8 \
  --limits 4,2 \
  --decode-tokens 256 \
  --repeats 5 \
  --output "${OUT_DIR}/prop1_16k_b8.json" \
  ${EXTRA_FLAGS}

echo "[2/2] Recovery overhead & ITL smoothness (Table V & Fig. 8(b)-(d))..."
python3 -m weirkv.vllm.bench_recovery \
  --model "${MODEL}" \
  --tp "${TP}" \
  --context-len 16634 \
  --burst-size 8 \
  --copy-permits 2 \
  --arrival-offsets 0.0,1.5,3.5 \
  --repeats 3 \
  --output "${OUT_DIR}/recovery_16k_b8.json" \
  ${EXTRA_FLAGS}
