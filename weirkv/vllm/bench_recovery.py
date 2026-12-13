#!/usr/bin/env python3
"""vLLM recovery-overhead and ITL smoothness benchmark (Table V & Fig. 8(b)-(d)).

Compares five designs on unmodified vLLM:
  1. `no_recovery`       : decodes from retained prefix blocks alone (latency floor).
  2. `full_prefix_copy`  : copies entire host cache (1.00L) per permit, unlimited decode.
  3. `weirkv`            : copies omitted slice + K (0.30L, 70% less copy memory), unlimited decode.
  4. `fixed_limit_k4/k2` : full-prefix copy with fixed concurrency limits rejected by the rule.
  5. `recompute`         : no host archive; forces chunked prefill inside vLLM's decode loop.

Safe by default: pass `--enable-gpu` to execute on GPUs.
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

from weirkv.vllm.boundary import (
    AsyncVLLMRecoveryClient,
    RecoveryError,
    VLLMRecoveryConfig,
    VLLMRecoveryController,
)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return float(sorted_vals[idx])


async def _generate_with_itl(
    engine: Any,
    sp_cls: Any,
    req_id: str,
    prompt_ids: list[int],
    max_tokens: int,
    seed: int,
) -> dict[str, Any]:
    params = sp_cls(temperature=0.0, max_tokens=max_tokens, ignore_eos=True, seed=seed)
    t0 = time.perf_counter()
    token_ts: list[float] = []
    n_tok = 0
    async for out in engine.generate(
        prompt={"prompt_token_ids": prompt_ids},
        sampling_params=params,
        request_id=req_id,
    ):
        now = time.perf_counter()
        cur = len(out.outputs[0].token_ids) if out.outputs else 0
        if cur > n_tok:
            token_ts.append(now)
            n_tok = cur
    t1 = time.perf_counter()
    itls_ms = sorted((b - a) * 1000.0 for a, b in zip(token_ts, token_ts[1:]))
    ttft_s = (token_ts[0] - t0) if token_ts else (t1 - t0)
    decode_s = (token_ts[-1] - token_ts[0]) if len(token_ts) >= 2 else 0.0
    return {
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "e2e_s": t1 - t0,
        "n_tokens": n_tok,
        "itl_p50_ms": _percentile(itls_ms, 50.0),
        "itl_p99_ms": _percentile(itls_ms, 99.0),
        "itl_max_ms": max(itls_ms) if itls_ms else 0.0,
    }


async def _main_async(args: argparse.Namespace) -> int:
    offsets = [float(x) for x in args.arrival_offsets.split(",") if x.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    cfg = VLLMRecoveryConfig.from_model_config(
        args.model,
        tp_size=args.tp,
        context_tokens=args.context_len,
        copy_permits=args.copy_permits,
    )
    cfg_full = VLLMRecoveryConfig.from_model_config(
        args.model,
        tp_size=args.tp,
        context_tokens=args.context_len,
        copy_permits=args.copy_permits,
        copy_mode="full_prefix",
    )
    plan = {
        "benchmark": "vllm_recovery_table5",
        "model": args.model,
        "tp": args.tp,
        "context_tokens": args.context_len,
        "burst_size": args.burst_size,
        "copy_permits": args.copy_permits,
        "arrival_offsets_s": offsets,
        "modes": modes,
        "weirkv_copy_mib_per_gpu": round(cfg.copy_bytes_per_gpu() / (1024 ** 2), 1),
        "full_copy_mib_per_gpu": round(cfg_full.copy_bytes_per_gpu() / (1024 ** 2), 1),
        "output": args.output,
    }
    if not args.enable_gpu:
        print("[DRY-RUN] vLLM recovery benchmark plan (pass --enable-gpu to execute):")
        print(json.dumps(plan, indent=2))
        return 0

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_PLUGINS", "")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            dtype="bfloat16",
            tensor_parallel_size=args.tp,
            max_model_len=args.context_len + args.decode_tokens + 256,
            max_num_seqs=max(12, args.burst_size + 4),
            max_num_batched_tokens=2048,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_prefix_caching=True,
            enable_chunked_prefill=True,
            kv_cache_dtype="auto",
            disable_custom_all_reduce=True,
            seed=args.seed,
            disable_log_stats=True,
        )
    )

    worker = AsyncVLLMRecoveryClient(cfg)
    worker.start()
    worker.attach_loop(asyncio.get_running_loop())

    prompts = [
        [1000 + i * 17 + j for j in range(4)]
        + [2000 + ((i * 997 + k * 31) % 25000) for k in range(args.context_len - 4)]
        for i in range(args.burst_size)
    ]

    results: list[dict[str, Any]] = []
    try:
        for mode in modes:
            limit = 4 if mode == "fixed_limit_k4" else (2 if mode == "fixed_limit_k2" else None)
            copy_mode = "omitted_slice" if mode == "weirkv" else "full_prefix"
            controller = VLLMRecoveryController(copy_permits=args.copy_permits, concurrency_limit=limit)

            for offset_s in offsets:
                for rep in range(args.repeats):
                    # Warm prefix cache for non-recompute modes.
                    for i in range(args.burst_size):
                        await _generate_with_itl(engine, SamplingParams, f"w-{mode}-{offset_s}-{rep}-{i}", prompts[i], 1, args.seed)
                    await worker.call({"op": "RESET_PEAK"})

                    t_trial = time.perf_counter()

                    async def _one(idx: int) -> dict[str, Any]:
                        is_target = idx == 0
                        if is_target and offset_s > 0:
                            await asyncio.sleep(offset_s)
                        recovers = (mode != "no_recovery") and (idx % 2 == 1)
                        req_prompt = prompts[idx]
                        if mode == "recompute" and recovers:
                            # Force cache miss to trigger chunked-prefill recomputation inside vLLM.
                            req_prompt = [9000 + rep * 37 + idx] + prompts[idx][1:]
                        recover_fn = (
                            (lambda: worker.call({"op": "RECOVER", "slot": idx, "copy_mode": copy_mode}))
                            if (recovers and mode != "recompute")
                            else None
                        )
                        try:
                            res = await controller.run_request(
                                f"{mode}-d{offset_s}-r{rep}-i{idx}",
                                needs_recovery=recover_fn is not None,
                                recover_coro=recover_fn,
                                decode_coro_factory=lambda: _generate_with_itl(
                                    engine, SamplingParams, f"{mode}-d{offset_s}-r{rep}-i{idx}", req_prompt, args.decode_tokens, args.seed + idx
                                ),
                            )
                        except RecoveryError as exc:
                            res = dict(exc.record)
                        res["is_target"] = is_target
                        res["recovers"] = recovers
                        return res

                    rows = await asyncio.gather(*[asyncio.create_task(_one(i)) for i in range(args.burst_size)])
                    peak_info = await worker.call({"op": "GET_PEAK"})
                    failed_rows = [r for r in rows if not r.get("ok", True)]
                    ok_rows = [r for r in rows if r.get("ok", True)]
                    target_row = next(r for r in rows if r["is_target"])
                    target_e2e = target_row["e2e_s"] if target_row.get("ok", True) else None
                    all_e2e = statistics.mean(r["e2e_s"] for r in ok_rows) if ok_rows else None
                    ok_bystanders = [r for r in ok_rows if not r["recovers"] and r.get("decode")]
                    bystander_p99 = max(r["decode"]["itl_p99_ms"] for r in ok_bystanders) if ok_bystanders else None
                    rec = {
                        "mode": mode,
                        "offset_s": offset_s,
                        "rep": rep,
                        "ok": len(failed_rows) == 0,
                        "failed_count": len(failed_rows),
                        "failed_requests": failed_rows,
                        "target_e2e_s": round(target_e2e, 4) if target_e2e is not None else None,
                        "all_e2e_s": round(all_e2e, 4) if all_e2e is not None else None,
                        "bystander_itl_p99_ms": round(bystander_p99, 2) if bystander_p99 is not None else None,
                        "peak_copy_mib_per_gpu": peak_info.get("peak_live_mib_per_gpu", 0.0),
                        "wall_s": round(time.perf_counter() - t_trial, 4),
                    }
                    results.append(rec)
                    print(json.dumps(rec), flush=True)
    finally:
        worker.close()
        if hasattr(engine, "shutdown"):
            engine.shutdown()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    any_failed = any(not r.get("ok", True) for r in results)
    out_path.write_text(json.dumps({"plan": plan, "ok": not any_failed, "trials": results}, indent=2), encoding="utf-8")
    print(f"Saved vLLM recovery benchmark -> {out_path}")
    return 1 if any_failed else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--context-len", type=int, default=16634)
    ap.add_argument("--burst-size", type=int, default=8)
    ap.add_argument("--copy-permits", type=int, default=2)
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--arrival-offsets", default="0.0,1.5,3.5")
    ap.add_argument("--modes", default="no_recovery,full_prefix_copy,weirkv,fixed_limit_k4,fixed_limit_k2,recompute")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.76)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--output", default="runs/vllm_recovery.json")
    ap.add_argument("--enable-gpu", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_main_async(build_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
