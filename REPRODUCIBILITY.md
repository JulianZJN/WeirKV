# WeirKV Reproducibility & Artifact Evaluation Guide

This guide documents how to reproduce the empirical claims, tables, and figures of *WeirKV: Modeling and Controlling KV-Cache Recovery Contention in Shared LLM Serving*, structured for both **CPU-only artifact verification** (~1 minute) and **live GPU reproduction** (stream-per-request runtime and unmodified vLLM).

---

## 1. Software & Hardware Environment

| Component | Paper Evaluation Stack | Minimum Requirement |
| :--- | :--- | :--- |
| Python | 3.10–3.12 | 3.10+ |
| CPU-only verification | `numpy>=1.24`, `matplotlib>=3.8` | Any x86_64 / arm64 CPU |
| Stream-per-request runtime | `torch==2.5.1+cu121`, `transformers==4.57.6`, `accelerate==1.14.0` | 2× 24 GB GPUs (RTX 4090 / 4090D, H800, or A100) |
| vLLM continuous batching | `vllm==0.26.0`, `transformers>=4.50.0` | 2× or 4× 24 GB GPUs (`TP=2` or `TP=4`) |
| Evaluated models | `Qwen/Qwen3-8B`, `Qwen/Qwen3-4B`, `Qwen/Qwen2.5-14B` (BF16) | Downloaded from HuggingFace (Apache-2.0) |

Install dependencies:

```bash
# CPU-only (rule verification, tests, and full figure regeneration)
pip install -e ".[figures]"

# Stream-per-request GPU runtime
pip install -r requirements/stream.txt

# vLLM GPU runtime
pip install -r requirements/vllm.txt
```

---

## 2. Fast CPU-Only Verification (~1 Minute, No GPU Required)

All curated summary artifacts live in [`artifacts/`](artifacts/) (< 40 KB total, checksummed in [`artifacts/manifest.json`](artifacts/manifest.json)).

```bash
# 1. Verify Proposition 1 & Table I across the stream profile and all 11 vLLM settings (Table IV)
weirkv verify-paper

# 2. Verify WeirKV selects k=3 on the stream-per-request runtime
weirkv decide --profile artifacts/stream/theta_stream.csv --burst 8 --candidates 2,3,4,6

# 3. Regenerate empirical paper figures into figures/out/
weirkv figures --out figures/out

# 4. Run full CPU unit test suite (Proposition 1, affine b*, Eq. 5/10, Corollary 1,
#    CopyPermitPool, FIFODecodeGate deadlock freedom, PermanentHookRegistry equivalence)
python3 -m unittest discover -s tests -v
```

Expected key checks:
- Stream runtime (`artifacts/stream/theta_stream.csv`, $B=8$): selects **$k=3$** (smallest Case 1 limit; predicted $\Delta X = +11.12\%$, measured $+13.03\%$; Table III latency $-19.6\%$).
- vLLM (`artifacts/vllm/vllm_prop1_*.json`, 11 settings): **11/11** latency and throughput signs match, median $|\text{err}(\Delta M)| = 0.58$ pp; default action keeps $k=\infty$ across all workloads.
- `figures/out/` emits vector PDFs and PNGs for motivation/arrival validation, stream control (Fig. 7), vLLM evaluation (Fig. 8), and cross-platform + multi-turn service (Figs. 10–11).

---

## 3. Claim-to-Artifact Mapping

| Paper Claim / Result | Curated Artifact | Code & Reproduction Entry Point |
| :--- | :--- | :--- |
| **Table I & Prop. 1 / Cor. 1** (offline rule) | `artifacts/stream/theta_stream.csv` | `weirkv/rule.py`, `weirkv decide` |
| **Fig. 3 & Fig. 6** (arrival reversal & Eq. 5 integral) | `artifacts/stream/arrival_*.csv`, `continuous_reconstruction.csv` | `weirkv/rule.py:integrate_continuous_decode`, `figures/build_all.py` |
| **Table III & Fig. 7** (stream control, $k=3, m=2$) | `artifacts/stream/table3_stream_control.json`, `throughput_pred_vs_meas.csv` | `weirkv/runtime/`, `weirkv/profiler/stream_theta.py`, `experiments/exp2_stream_control.sh` |
| **Table IV & Fig. 8(a)** (11/11 vLLM rule cells) | `artifacts/vllm/vllm_prop1_*.json` | `weirkv/profiler/vllm_theta.py`, `weirkv/vllm/bench_synchronous.py` |
| **Table V & Fig. 8(b–d)** (vLLM recovery & ITL) | `artifacts/vllm/table5_vllm_recovery.json` | `weirkv/vllm/boundary.py`, `weirkv/vllm/bench_recovery.py`, `bench_openhands.py` |
| **Fig. 10** (cross-platform 4090 / H800 / A100) | `artifacts/stream/cross_concurrency_sweep.csv`, `cross_platform_summary.json` | `weirkv/runtime/decode_engine.py` |
| **Fig. 11** (open-arrival 4-turn service, $k=3$ slots) | `artifacts/service/service_six_blocks.json` | `weirkv/runtime/service.py`, `experiments/exp4_multiturn_service.sh` |

---

## 4. Live GPU Reproduction Protocol

All GPU scripts default to `--dry-run` safety mode; pass `--enable-gpu` to execute on live CUDA devices.

### Step A: Offline Step-Time Profiling (~5 minutes per engine)
```bash
# Stream-per-request (2x 24GB GPUs)
weirkv profile stream --model Qwen/Qwen3-8B --context-len 16634 --concurrencies 1,2,3,4,6,8 --repeats 5 --output runs/stream_theta --enable-gpu

# vLLM (TP=2 on 2x 24GB GPUs)
weirkv profile vllm --model Qwen/Qwen3-8B --tp 2 --lengths 16634,32768 --batches 1,2,4,8 --repeats 3 --output runs/vllm_theta --enable-gpu
```

### Step B: vLLM Synchronous Validation & Recovery Overhead (~15 minutes)
```bash
EXTRA_FLAGS="--enable-gpu" bash experiments/exp3_vllm_eval.sh
```
Checkpoints to verify on your GPU run:
1. Omitted-slice copy memory is **70% lower** than full-prefix copy (`~702 MiB` vs. `~2,339 MiB` per GPU at 16.6K on Qwen3-8B TP=2).
2. Co-running 99th-percentile ITL stays within **1.5 ms** of no-recovery, whereas chunked-prefill recomputation inflates P99 ITL by **15–19×**.
3. Measured $\Delta M$ and $\Delta X$ match Proposition 1's sign on every tested limit.

### Step C: Optional OpenHands Variable-Length Replay
Raw OpenHands SWE-rebench trajectories are not redistributed here. Download the upstream parquet dataset under its license, then run:
```bash
python3 -m workloads.openhands_prepare \
  --input-parquet /path/to/openhands_trajectories.parquet \
  --model Qwen/Qwen3-8B \
  --output-dir runs/openhands_stratified

python3 -m weirkv.vllm.bench_openhands \
  --model Qwen/Qwen3-8B \
  --dataset-dir runs/openhands_stratified \
  --enable-gpu
```

### Step D: Stream-per-Request Controlled Trials & Multi-Turn Service
```bash
# Paired stream-per-request recovery control (Table III)
EXTRA_FLAGS="--enable-gpu" bash experiments/exp2_stream_control.sh

# Open-arrival four-turn agent service (Fig. 11)
EXTRA_FLAGS="--enable-gpu" bash experiments/exp4_multiturn_service.sh
```
Checkpoints to verify on your GPU run:
- Restored KV positions and greedy token outputs are **100% identical** (`output_identical: true`) across all compared designs.
- Peak active decoding concurrency obeys $b \le k$ (strict FIFO admission) and concurrent copy permits stay within $m$.
- Under high-load multi-turn service, WeirKV ($k=3$ slots) beats 8 concurrent sessions on response time, goodput, and peak GPU memory simultaneously.
