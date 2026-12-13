#!/usr/bin/env python3
"""Offline decode step-time profiler theta(b) for the stream-per-request runtime (§V-D).

Methodology (matches Section V-D & Fig. 7(a)):
  - Places model transformer layers evenly across visible GPUs in BF16.
  - Installs idle permanent attention hooks so profiled step times match WeirKV serving.
  - Builds one retained KV cache (fraction r of context length L) on pinned host memory.
  - For each concurrency b in randomized repeats: launches b threads, each on its own
    per-GPU CUDA stream, synchronizes them at a barrier, warms up for 8 decode steps,
    and times 128 consecutive decode steps with CUDA events (followed by a runway tail so
    no peer finishes early during the measurement window).
  - Writes theta(b) CSV ready for `weirkv decide --profile <out.csv>`.

Safe by default: pass `--enable-gpu` to execute on CUDA GPUs; without it, prints the
validated execution plan in dry-run mode.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random
import statistics
import threading
import time
from typing import Any, Sequence

from weirkv.rule import StepTimeProfile, select_concurrency_limit


DEFAULT_CONCURRENCIES = (1, 2, 3, 4, 6, 8)


def _summarize_runs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_b: dict[int, list[float]] = {}
    for rec in records:
        by_b.setdefault(int(rec["b"]), []).append(float(rec["tpot_ms"]))
    rows: list[dict[str, Any]] = []
    for b in sorted(by_b):
        vals = by_b[b]
        mean_ms = statistics.mean(vals)
        sd_ms = statistics.stdev(vals) if len(vals) > 1 else 0.0
        rows.append(
            {
                "b": b,
                "theta_ms": round(mean_ms, 4),
                "std_ms": round(sd_ms, 4),
                "repeats": len(vals),
            }
        )
    return rows


def run_profile(args: argparse.Namespace) -> int:
    concurrencies = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    out_dir = Path(args.output)

    plan = {
        "engine": "stream-per-request",
        "model": args.model,
        "context_tokens": args.context_len,
        "retained_ratio": args.retained_ratio,
        "concurrencies": concurrencies,
        "repeats": args.repeats,
        "warmup_tokens": args.warmup,
        "measured_tokens": args.measure_tokens,
        "runway_tokens": args.runway,
        "seed": args.seed,
        "output_dir": str(out_dir),
    }

    if not args.enable_gpu:
        print("[DRY-RUN] Stream-per-request theta(b) profiling plan (pass --enable-gpu to execute):")
        print(json.dumps(plan, indent=2))
        return 0

    import torch
    from weirkv.runtime.attention_scorer import PermanentHookRegistry
    from weirkv.runtime.decode_engine import StreamDecodeEngine

    out_dir.mkdir(parents=True, exist_ok=True)
    engine = StreamDecodeEngine.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    retained_len = int(round(args.context_len * args.retained_ratio))
    suffix_len = args.suffix_len

    # Prepare one deterministic full KV archive in pinned host memory; gather retained slice per lane.
    prompt_ids = [1000 + (i * 31) % 25000 for i in range(args.context_len)]
    suffix_ids = [2000 + (i * 17) % 25000 for i in range(suffix_len)]
    retained_positions = tuple(range(retained_len))
    cpu_archive, cache_devices = engine.prefill_to_pinned_archive(prompt_ids)

    total_steps = args.warmup + args.measure_tokens + args.runway
    start_idx = args.warmup - 1
    end_idx = start_idx + args.measure_tokens

    records: list[dict[str, Any]] = []
    hooks = PermanentHookRegistry(engine.model)
    hooks.install()

    try:
        with ThreadPoolExecutor(max_workers=max(concurrencies)) as pool:
            rng = random.Random(args.seed)
            for repeat in range(1, args.repeats + 1):
                order = list(concurrencies)
                rng.shuffle(order)
                for b in order:
                    barrier = threading.Barrier(b)

                    def _lane(lane_id: int) -> dict[str, Any]:
                        streams = engine.get_thread_streams()
                        marks: dict[int, list[Any]] = {}
                        host_ns: dict[int, int] = {}

                        def on_step(step_idx: int) -> None:
                            if step_idx in (start_idx, end_idx):
                                evs = []
                                for s in streams:
                                    ev = torch.cuda.Event(enable_timing=True)
                                    ev.record(s)
                                    evs.append(ev)
                                marks[step_idx] = evs
                            if step_idx in (start_idx, end_idx, total_steps - 1):
                                host_ns[step_idx] = time.perf_counter_ns()

                        try:
                            with engine.stream_scope(streams), torch.inference_mode():
                                gpu_cache = engine.copy_archive_to_gpu(cpu_archive, cache_devices, retained_positions)
                                logits, live_cache = engine.prefill_suffix(
                                    gpu_cache,
                                    suffix_ids,
                                    logical_offset=args.context_len,
                                )
                                engine.sync_streams(streams)
                                barrier.wait(timeout=180)
                                engine.greedy_decode(
                                    live_cache,
                                    logits,
                                    next_logical_pos=args.context_len + suffix_len,
                                    max_new_tokens=total_steps,
                                    ignore_eos=True,
                                    step_callback=on_step,
                                )
                                engine.sync_streams(streams)
                            gpu_ms = [
                                a.elapsed_time(z)
                                for a, z in zip(marks[start_idx], marks[end_idx])
                            ]
                            return {
                                "lane": lane_id,
                                "tpot_ms": max(gpu_ms) / float(args.measure_tokens),
                                "end_ns": host_ns[end_idx],
                                "last_ns": host_ns[total_steps - 1],
                            }
                        except BaseException:
                            barrier.abort()
                            raise

                    futs = [pool.submit(_lane, i) for i in range(b)]
                    lanes = [f.result() for f in futs]
                    tpot_ms = statistics.mean(l["tpot_ms"] for l in lanes)
                    all_overlap = min(l["last_ns"] for l in lanes) >= max(l["end_ns"] for l in lanes)
                    rec = {
                        "repeat": repeat,
                        "b": b,
                        "tpot_ms": tpot_ms,
                        "all_lanes_overlapped": all_overlap,
                    }
                    records.append(rec)
                    print(json.dumps(rec), flush=True)
    finally:
        hooks.uninstall()

    summary_rows = _summarize_runs(records)
    csv_path = out_dir / "theta_stream.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["b", "theta_ms", "std_ms", "repeats"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)

    profile = StepTimeProfile(
        theta_ms={int(r["b"]): float(r["theta_ms"]) for r in summary_rows},
        engine="stream-per-request",
        model=args.model,
        context_tokens=args.context_len,
    )
    decision = select_concurrency_limit(profile, burst_size=max(concurrencies))
    decision_payload = {
        "measurement_config": {
            "engine_impl": "weirkv.runtime.StreamDecodeEngine.greedy_decode",
            "model": args.model,
            "context_tokens": args.context_len,
            "retained_ratio": args.retained_ratio,
            "suffix_len": args.suffix_len,
            "concurrencies": concurrencies,
            "repeats": args.repeats,
            "warmup_tokens": args.warmup,
            "measured_tokens": args.measure_tokens,
            "runway_tokens": args.runway,
            "seed": args.seed,
        },
        "theta_ms": {str(r["b"]): r["theta_ms"] for r in summary_rows},
        **decision.to_dict(),
    }
    (out_dir / "decision.json").write_text(json.dumps(decision_payload, indent=2), encoding="utf-8")
    print(f"\nSaved profile -> {csv_path}")
    print(f"Recommended concurrency limit: {decision.recommended_limit or 'unlimited'} ({decision.rationale})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-8B", help="HuggingFace model ID or local path.")
    ap.add_argument("--context-len", type=int, default=16634, help="Logical prefix context length L.")
    ap.add_argument("--retained-ratio", type=float, default=0.75, help="Fraction r of context retained on GPU.")
    ap.add_argument("--suffix-len", type=int, default=69, help="Query suffix length appended before decoding.")
    ap.add_argument("--concurrencies", default="1,2,3,4,6,8", help="Comma-separated concurrency levels b.")
    ap.add_argument("--repeats", type=int, default=5, help="Number of randomized sweep repeats.")
    ap.add_argument("--warmup", type=int, default=8, help="Warmup decode steps before timing.")
    ap.add_argument("--measure-tokens", type=int, default=128, help="Timed consecutive decode steps.")
    ap.add_argument("--runway", type=int, default=24, help="Tail steps so all peers stay active during timing.")
    ap.add_argument("--seed", type=int, default=20261211, help="Random seed for sweep order.")
    ap.add_argument("--output", default="runs/theta_stream", help="Output directory for CSV and decision JSON.")
    ap.add_argument("--enable-gpu", action="store_true", help="Execute on live CUDA GPUs (default is dry-run).")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    return run_profile(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
