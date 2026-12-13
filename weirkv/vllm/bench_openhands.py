#!/usr/bin/env python3
"""OpenHands variable-length coding-agent replay on vLLM (Table V & Corollary 1).

Replays real OpenHands repository prompts (10.2K-16.5K input tokens, 41-512 output tokens)
prepared by `workloads/openhands_prepare.py`, testing skewed output lengths under
no_recovery, full_prefix_copy, WeirKV (omitted slice, unlimited), and rejected fixed limits.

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


def load_openhands_prompts(dataset_dir: Path, max_prompts: int = 24) -> list[dict[str, Any]]:
    """Load stratified prompt records emitted by `workloads/openhands_prepare.py`."""
    jsonl_path = dataset_dir / "test_prompts.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"Prepared OpenHands prompts not found at {jsonl_path}. "
            "Run `python -m workloads.openhands_prepare` first."
        )
    records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return records[:max_prompts]


async def _main_async(args: argparse.Namespace) -> int:
    plan = {
        "benchmark": "vllm_openhands_varlen",
        "model": args.model,
        "dataset_dir": args.dataset_dir,
        "tp": args.tp,
        "burst_size": args.burst_size,
        "copy_permits": args.copy_permits,
        "modes": args.modes.split(","),
        "output": args.output,
    }
    if not args.enable_gpu:
        print("[DRY-RUN] OpenHands variable-length vLLM plan (pass --enable-gpu to execute):")
        print(json.dumps(plan, indent=2))
        return 0

    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_PLUGINS", "")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    records = load_openhands_prompts(Path(args.dataset_dir), max_prompts=args.max_prompts)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenized = [
        {
            "id": r["instance_id"],
            "prompt_ids": tokenizer.encode(r["prompt_text"], add_special_tokens=False),
            "max_tokens": int(r.get("target_output_tokens", 256)),
        }
        for r in records
    ]
    mean_ctx = int(statistics.mean(len(x["prompt_ids"]) for x in tokenized))
    cfg = VLLMRecoveryConfig.from_model_config(
        args.model, tp_size=args.tp, context_tokens=mean_ctx, copy_permits=args.copy_permits
    )
    engine = AsyncLLM.from_engine_args(
        AsyncEngineArgs(
            model=args.model,
            dtype="bfloat16",
            tensor_parallel_size=args.tp,
            max_model_len=max(len(x["prompt_ids"]) + x["max_tokens"] for x in tokenized) + 256,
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

    async def _gen(req_id: str, prompt_ids: list[int], max_tokens: int) -> float:
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=False, seed=args.seed)
        t0 = time.perf_counter()
        async for _ in engine.generate(prompt={"prompt_token_ids": prompt_ids}, sampling_params=sp, request_id=req_id):
            pass
        return time.perf_counter() - t0

    summary: dict[str, Any] = {}
    try:
        batch = tokenized[: args.burst_size]
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            limit = 4 if mode == "fixed_limit_k4" else (2 if mode == "fixed_limit_k2" else None)
            copy_mode = "omitted_slice" if mode == "weirkv" else "full_prefix"
            controller = VLLMRecoveryController(copy_permits=args.copy_permits, concurrency_limit=limit)

            for i, item in enumerate(batch):
                await _gen(f"warm-{mode}-{i}", item["prompt_ids"], 1)

            async def _one(i: int) -> dict[str, Any]:
                item = batch[i]
                recovers = (mode != "no_recovery") and (i % 2 == 1)
                rec_fn = (lambda: worker.call({"op": "RECOVER", "slot": i, "copy_mode": copy_mode})) if recovers else None
                try:
                    return await controller.run_request(
                        f"{mode}-{i}",
                        needs_recovery=rec_fn is not None,
                        recover_coro=rec_fn,
                        decode_coro_factory=lambda: _gen(f"{mode}-run-{i}", item["prompt_ids"], item["max_tokens"]),
                    )
                except RecoveryError as exc:
                    return dict(exc.record)

            rows = await asyncio.gather(*[asyncio.create_task(_one(i)) for i in range(len(batch))])
            failed_rows = [r for r in rows if not r.get("ok", True)]
            ok_rows = [r for r in rows if r.get("ok", True)]
            summary[mode] = {
                "ok": len(failed_rows) == 0,
                "failed_count": len(failed_rows),
                "failed_requests": failed_rows,
                "target_e2e_s": round(rows[0]["e2e_s"], 4) if rows[0].get("ok", True) else None,
                "all_e2e_s": round(statistics.mean(r["e2e_s"] for r in ok_rows), 4) if ok_rows else None,
            }
    finally:
        worker.close()
        if hasattr(engine, "shutdown"):
            engine.shutdown()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    any_failed = any(not v.get("ok", True) for v in summary.values())
    out_path.write_text(json.dumps({"plan": plan, "ok": not any_failed, "summary": summary}, indent=2), encoding="utf-8")
    print(f"Saved OpenHands vLLM benchmark -> {out_path}")
    return 1 if any_failed else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--dataset-dir", required=True, help="Directory generated by workloads/openhands_prepare.py.")
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--burst-size", type=int, default=8)
    ap.add_argument("--max-prompts", type=int, default=24)
    ap.add_argument("--copy-permits", type=int, default=2)
    ap.add_argument("--modes", default="no_recovery,full_prefix_copy,weirkv,fixed_limit_k4,fixed_limit_k2")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.76)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--output", default="runs/vllm_openhands.json")
    ap.add_argument("--enable-gpu", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_main_async(build_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
