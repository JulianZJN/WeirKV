#!/usr/bin/env python3
"""Synchronous vLLM burst validation of Proposition 1 across candidate limits (Table IV).

Profiles theta(b) on the exact loaded vLLM engine, computes a priori Proposition 1
predictions (Delta M and Delta X), and executes synchronous warm-prefix bursts under
unlimited (k=B) and limited (k in --limits) FIFO admission.

Safe by default: pass `--enable-gpu` to run on GPUs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Sequence

from weirkv.concurrency import AsyncFIFODecodeGate
from weirkv.rule import StepTimeProfile, evaluate_limit


async def _run_req(
    engine: Any,
    sp_cls: Any,
    req_id: str,
    prompt_ids: list[int],
    max_tokens: int,
    seed: int,
) -> tuple[float, float, int]:
    params = sp_cls(temperature=0.0, max_tokens=max_tokens, ignore_eos=True, seed=seed)
    t0 = time.perf_counter()
    first_t: float | None = None
    last_t: float | None = None
    ntok = 0
    async for out in engine.generate(
        prompt={"prompt_token_ids": prompt_ids},
        sampling_params=params,
        request_id=req_id,
    ):
        now = time.perf_counter()
        cur = len(out.outputs[0].token_ids) if out.outputs else 0
        if cur > ntok:
            if first_t is None:
                first_t = now
            last_t = now
            ntok = cur
    if first_t is None or last_t is None:
        return (time.perf_counter() - t0, 0.0, 0)
    return (first_t - t0, last_t - first_t, ntok)


async def _main_async(args: argparse.Namespace) -> int:
    limits = [int(x) for x in args.limits.split(",") if x.strip()]
    plan = {
        "benchmark": "vllm_synchronous_proposition1",
        "model": args.model,
        "tp": args.tp,
        "context_tokens": args.context_len,
        "burst_size": args.burst_size,
        "candidate_limits": limits,
        "decode_tokens": args.decode_tokens,
        "repeats": args.repeats,
        "output": args.output,
    }
    if not args.enable_gpu:
        print("[DRY-RUN] vLLM Proposition 1 validation plan (pass --enable-gpu to execute):")
        print(json.dumps(plan, indent=2))
        return 0

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_PLUGINS", "")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    burst = args.burst_size
    ctx_len = args.context_len
    engine_args = AsyncEngineArgs(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        max_model_len=ctx_len + args.decode_tokens + 256,
        max_num_seqs=max(12, burst + 4),
        max_num_batched_tokens=2048,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        kv_cache_dtype="auto",
        disable_custom_all_reduce=True,
        seed=args.seed,
        disable_log_stats=True,
    )
    engine = AsyncLLM.from_engine_args(engine_args)

    prompts = [
        [1000 + i * 29 + j for j in range(4)]
        + [2000 + ((i * 997 + k * 31) % 25000) for k in range(ctx_len - 4)]
        for i in range(burst)
    ]

    # Step 1: offline theta(b) measurement via 32/160-token difference method.
    thetas: dict[int, float] = {}
    for b in sorted(set(limits + [burst])):
        for i in range(b):
            await _run_req(engine, SamplingParams, f"warm-b{b}-i{i}", prompts[i], 1, args.seed)
        await asyncio.gather(*[_run_req(engine, SamplingParams, f"wd-b{b}-i{i}", prompts[i], 16, args.seed) for i in range(b)])
        samples: list[float] = []
        for rep in range(3):
            for i in range(b):
                await _run_req(engine, SamplingParams, f"r1-b{b}-r{rep}-i{i}", prompts[i], 1, args.seed)
            r32 = await asyncio.gather(*[_run_req(engine, SamplingParams, f"s32-b{b}-r{rep}-i{i}", prompts[i], 32, args.seed) for i in range(b)])
            for i in range(b):
                await _run_req(engine, SamplingParams, f"r2-b{b}-r{rep}-i{i}", prompts[i], 1, args.seed)
            r160 = await asyncio.gather(*[_run_req(engine, SamplingParams, f"s160-b{b}-r{rep}-i{i}", prompts[i], 160, args.seed) for i in range(b)])
            samples.append(((statistics.mean(x[1] for x in r160) - statistics.mean(x[1] for x in r32)) / 128.0) * 1000.0)
        thetas[b] = statistics.mean(samples)

    profile = StepTimeProfile(theta_ms=thetas, engine="vllm", model=args.model, context_tokens=ctx_len, tp_size=args.tp)
    evals = {k: evaluate_limit(profile, burst, k) for k in limits}

    # Step 2: synchronous bursts under unlimited vs FIFO-limited concurrency.
    mode_order = [burst] + limits
    trials: list[dict[str, Any]] = []
    for rep in range(args.repeats):
        for k in mode_order:
            mode_name = "unlimited" if k == burst else f"limit_k{k}"
            for i in range(burst):
                await _run_req(engine, SamplingParams, f"apc-{mode_name}-r{rep}-i{i}", prompts[i], 1, args.seed)
            gate = AsyncFIFODecodeGate(limit=None if k == burst else k)
            t0 = time.perf_counter()

            async def _one(idx: int) -> dict[str, float]:
                arr = time.perf_counter()
                async with gate.admit(f"r{idx}") as w_s:
                    ttft, dec, ntok = await _run_req(
                        engine, SamplingParams, f"{mode_name}-r{rep}-i{idx}", prompts[idx], args.decode_tokens, args.seed + idx
                    )
                return {"wait_s": w_s, "ttft_s": ttft, "decode_s": dec, "e2e_s": time.perf_counter() - arr, "n_tokens": ntok}

            rows = await asyncio.gather(*[asyncio.create_task(_one(i)) for i in range(burst)])
            wall = time.perf_counter() - t0
            trials.append(
                {
                    "mode": mode_name,
                    "k": k,
                    "rep": rep,
                    "wall_s": round(wall, 4),
                    "mean_e2e_s": round(statistics.mean(r["e2e_s"] for r in rows), 4),
                    "throughput_req_s": round(burst / wall, 4),
                }
            )

    base_m = statistics.mean(t["mean_e2e_s"] for t in trials if t["k"] == burst)
    base_x = statistics.mean(t["throughput_req_s"] for t in trials if t["k"] == burst)
    summary: dict[str, Any] = {}
    for k in mode_order:
        mode_name = "unlimited" if k == burst else f"limit_k{k}"
        ts = [t for t in trials if t["k"] == k]
        me = statistics.mean(t["mean_e2e_s"] for t in ts)
        mx = statistics.mean(t["throughput_req_s"] for t in ts)
        summary[mode_name] = {
            "k": k,
            "mean_e2e_s": round(me, 4),
            "meas_delta_m_pct": round((me / base_m - 1.0) * 100.0, 2),
            "throughput_req_s": round(mx, 4),
            "meas_delta_x_pct": round((mx / base_x - 1.0) * 100.0, 2),
            "prediction": evals[k].to_dict() if k in evals else None,
        }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "tp": args.tp,
                "context_tokens": ctx_len,
                "burst_size": burst,
                "theta_ms": thetas,
                "summary": summary,
                "trials": trials,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if hasattr(engine, "shutdown"):
        engine.shutdown()
    print(f"Saved Proposition 1 vLLM validation -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--context-len", type=int, default=16634)
    ap.add_argument("--burst-size", type=int, default=8)
    ap.add_argument("--limits", default="4,2")
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--output", default="runs/vllm_prop1.json")
    ap.add_argument("--enable-gpu", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_main_async(build_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
