#!/usr/bin/env python3
"""Offline decode step-time profiler theta(b) for unmodified vLLM (§V-D).

Methodology (matches Section V-D & Table IV):
  - Uses paired short (N1=32) vs long (N2=160) synchronous decode bursts at each batch
    size b so prefill and scheduling startup cancel out:
        theta(b) = (T_decode(N2) - T_decode(N1)) / (N2 - N1).
  - Runs with unmodified vLLM AsyncLLM (CUDA graphs, FlashAttention, prefix caching, and
    chunked prefill enabled).
  - Writes JSON + per-context CSV profiles ready for `weirkv decide`.

Safe by default: pass `--enable-gpu` to launch vLLM on GPUs; without it, prints the
validated sweep matrix in dry-run mode.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Sequence

from weirkv.rule import StepTimeProfile, select_concurrency_limit


async def _run_one(
    engine: Any,
    sampling_params_cls: Any,
    req_id: str,
    prompt_ids: list[int],
    max_tokens: int,
    seed: int,
) -> tuple[float, float, int]:
    params = sampling_params_cls(temperature=0.0, max_tokens=max_tokens, ignore_eos=True, seed=seed)
    t0 = time.perf_counter()
    first_t: float | None = None
    last_t: float | None = None
    n_tok = 0
    async for out in engine.generate(
        prompt={"prompt_token_ids": prompt_ids},
        sampling_params=params,
        request_id=req_id,
    ):
        now = time.perf_counter()
        cur = len(out.outputs[0].token_ids) if out.outputs else 0
        if cur > n_tok:
            if first_t is None:
                first_t = now
            last_t = now
            n_tok = cur
    if first_t is None or last_t is None:
        return (time.perf_counter() - t0, 0.0, 0)
    return (first_t - t0, last_t - first_t, n_tok)


async def _measure_batch(
    engine: Any,
    sampling_params_cls: Any,
    prompts: list[list[int]],
    max_tokens: int,
    tag: str,
    seed: int,
) -> float:
    tasks = [
        asyncio.create_task(_run_one(engine, sampling_params_cls, f"{tag}-r{i}", p, max_tokens, seed + i))
        for i, p in enumerate(prompts)
    ]
    res = await asyncio.gather(*tasks)
    return statistics.mean(r[1] for r in res)


async def _run_async(args: argparse.Namespace) -> int:
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    out_dir = Path(args.output)

    plan = {
        "engine": "vllm",
        "model": args.model,
        "tp": args.tp,
        "lengths": lengths,
        "batches": batches,
        "n_short": args.n_short,
        "n_long": args.n_long,
        "repeats": args.repeats,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "output_dir": str(out_dir),
    }
    if not args.enable_gpu:
        print("[DRY-RUN] vLLM theta(b) profiling plan (pass --enable-gpu to execute):")
        print(json.dumps(plan, indent=2))
        return 0

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_PLUGINS", "")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    out_dir.mkdir(parents=True, exist_ok=True)
    max_len = max(lengths) + args.n_long + 64
    max_b = max(batches)
    delta_tokens = float(args.n_long - args.n_short)

    engine_args = AsyncEngineArgs(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        max_model_len=max_len,
        max_num_seqs=max(12, max_b + 4),
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        kv_cache_dtype="auto",
        disable_custom_all_reduce=True,
        seed=args.seed,
        disable_log_stats=True,
    )
    t0 = time.perf_counter()
    engine = AsyncLLM.from_engine_args(engine_args)
    print(f"[vLLM] Ready ({args.model}, TP={args.tp}) in {time.perf_counter() - t0:.1f}s", flush=True)

    results: dict[str, Any] = {
        "engine": "vllm",
        "model": args.model,
        "tp": args.tp,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "cells": {},
        "decisions": {},
    }

    for ctx_len in lengths:
        prompts = [
            [1000 + ctx_len % 997 + i * 19 + j for j in range(4)]
            + [2000 + ((i * 997 + k * 31 + ctx_len) % 25000) for k in range(ctx_len - 4)]
            for i in range(max_b)
        ]
        cell_out: dict[str, Any] = {}
        print(f"\n=== Context L={ctx_len} ===", flush=True)
        for b in batches:
            try:
                for i in range(b):
                    await _run_one(engine, SamplingParams, f"warm-L{ctx_len}-b{b}-i{i}", prompts[i], 1, args.seed)
                await _measure_batch(engine, SamplingParams, prompts[:b], 16, f"wdec-L{ctx_len}-b{b}", args.seed)
                thetas: list[float] = []
                for rep in range(args.repeats):
                    for i in range(b):
                        await _run_one(engine, SamplingParams, f"re1-L{ctx_len}-b{b}-r{rep}-i{i}", prompts[i], 1, args.seed)
                    t_short = await _measure_batch(
                        engine, SamplingParams, prompts[:b], args.n_short, f"s{args.n_short}-L{ctx_len}-b{b}-r{rep}", args.seed + rep
                    )
                    for i in range(b):
                        await _run_one(engine, SamplingParams, f"re2-L{ctx_len}-b{b}-r{rep}-i{i}", prompts[i], 1, args.seed)
                    t_long = await _measure_batch(
                        engine, SamplingParams, prompts[:b], args.n_long, f"s{args.n_long}-L{ctx_len}-b{b}-r{rep}", args.seed + rep
                    )
                    thetas.append(((t_long - t_short) / delta_tokens) * 1000.0)
                mean_th = statistics.mean(thetas)
                std_th = statistics.stdev(thetas) if len(thetas) > 1 else 0.0
                cell_out[str(b)] = {
                    "theta_ms": round(mean_th, 4),
                    "std_ms": round(std_th, 4),
                    "reps": [round(x, 4) for x in thetas],
                }
                print(f"  b={b}: theta={mean_th:.3f} +/- {std_th:.3f} ms", flush=True)
            except Exception as exc:
                print(f"  b={b}: skipped ({exc})", flush=True)
                break

        results["cells"][str(ctx_len)] = cell_out
        if len(cell_out) >= 2:
            prof = StepTimeProfile(
                theta_ms={int(k): float(v["theta_ms"]) for k, v in cell_out.items()},
                engine="vllm",
                model=args.model,
                context_tokens=ctx_len,
                tp_size=args.tp,
            )
            dec = select_concurrency_limit(prof, burst_size=max(prof.concurrencies))
            results["decisions"][str(ctx_len)] = dec.to_dict()
            csv_path = out_dir / f"theta_vllm_L{ctx_len}.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["b", "theta_ms", "std_ms"], lineterminator="\n")
                w.writeheader()
                for b_str in sorted(cell_out, key=int):
                    w.writerow({"b": int(b_str), "theta_ms": cell_out[b_str]["theta_ms"], "std_ms": cell_out[b_str]["std_ms"]})
            print(f"  [Rule] {dec.rationale}", flush=True)

    json_path = out_dir / "theta_vllm.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if hasattr(engine, "shutdown"):
        engine.shutdown()
    print(f"\nSaved -> {json_path}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-8B", help="HuggingFace model ID or local path.")
    ap.add_argument("--tp", type=int, default=2, help="Tensor-parallel size.")
    ap.add_argument("--lengths", default="16634,24576,32768", help="Comma-separated context lengths L.")
    ap.add_argument("--batches", default="1,2,4,8", help="Comma-separated concurrency levels b.")
    ap.add_argument("--n-short", type=int, default=32, help="Short decode length N1.")
    ap.add_argument("--n-long", type=int, default=160, help="Long decode length N2.")
    ap.add_argument("--repeats", type=int, default=3, help="Repeats per (L, b) cell.")
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048, help="vLLM chunked prefill token budget.")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.88, help="vLLM GPU memory fraction.")
    ap.add_argument("--seed", type=int, default=20261130, help="Random seed.")
    ap.add_argument("--output", default="runs/theta_vllm", help="Output directory.")
    ap.add_argument("--enable-gpu", action="store_true", help="Execute on live CUDA GPUs (default is dry-run).")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_run_async(build_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
