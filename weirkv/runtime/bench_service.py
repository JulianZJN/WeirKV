#!/usr/bin/env python3
"""Open-arrival four-turn agent service benchmark (Fig. 11, Section VI-F).

Replays matched blocks of four-turn stateful sessions arriving at fixed intervals
(24.7 s low load or 12.4 s high load). Matching Section VI-F (TPDS), the paired
3-slot vs 8-slot comparison (`weirkv_k3` vs `no_lock_8`) holds the lock-free
recovery mechanism and copy-permit budget identical and varies ONLY the session
slot limit (`session_slots`). `copy_first_4` compares passive lock reordering at
four session slots.

Safe by default: pass `--enable-gpu` to execute on live CUDA GPUs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from weirkv.concurrency import CopyPermitPool, ReadWriteRecoveryLock
from weirkv.runtime.attention_scorer import PermanentHookRegistry
from weirkv.runtime.decode_engine import RecoveryDesign, StreamDecodeEngine
from weirkv.runtime.service import OpenArrivalServiceRunner, SessionSpec
from workloads.stateful_toolcall import (
    generate_stateful_context,
    verify_context_integrity,
    verify_tool_call,
)


# Paired 3-slot vs 8-slot designs use the SAME lock-free recovery mechanism
# (`RecoveryDesign.WEIRKV` with shared `copy_permits`) and vary only `session_slots`.
SERVICE_CONFIGS: dict[str, tuple[RecoveryDesign, int]] = {
    "weirkv_k2": (RecoveryDesign.WEIRKV, 2),
    "weirkv_k3": (RecoveryDesign.WEIRKV, 3),
    "copy_first_4": (RecoveryDesign.COPY_FIRST, 4),
    "no_lock_8": (RecoveryDesign.WEIRKV, 8),
}


def run_benchmark(args: argparse.Namespace) -> int:
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs if c not in SERVICE_CONFIGS]
    if unknown:
        raise ValueError(f"Unknown service config(s): {unknown}. Valid: {sorted(SERVICE_CONFIGS)}")

    run_mode = "smoke" if args.sessions_per_block < 16 else "single_block_16"
    plan = {
        "benchmark": "open_arrival_multiturn_service_fig11",
        "run_mode": run_mode,
        "model": args.model,
        "sessions_per_block": args.sessions_per_block,
        "inter_arrival_s": args.inter_arrival_s,
        "context_tokens": args.context_len,
        "retained_ratio": args.retained_ratio,
        "copy_permits": args.copy_permits,
        "slo_s": args.slo_s,
        "configs": configs,
        "output": args.output,
    }
    if not args.enable_gpu:
        print("[DRY-RUN] Open-arrival multi-turn service plan (pass --enable-gpu to execute):")
        print(json.dumps(plan, indent=2))
        return 0

    import torch

    engine = StreamDecodeEngine.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    hooks = PermanentHookRegistry(engine.model)
    hooks.install()

    contexts = [
        generate_stateful_context(
            i,
            seed=args.seed,
            target_tokens=args.context_len,
            tokenizer=engine.tokenizer,
            retained_ratio=args.retained_ratio,
        )
        for i in range(args.sessions_per_block)
    ]
    integrity_reports = [
        verify_context_integrity(
            ctx,
            tokenizer=engine.tokenizer,
            max_tokens=args.context_len,
            retained_ratio=args.retained_ratio,
        )
        for ctx in contexts
    ]
    total_q = sum(r["total_queries"] for r in integrity_reports)
    intact_q = sum(r["intact_in_full"] for r in integrity_reports)
    omitted_q = sum(r["omitted_updates"] for r in integrity_reports)
    print(
        f"[Context integrity] {intact_q}/{total_q} queries intact in archived prefixes "
        f"(<= {args.context_len} tokens, {omitted_q} updates omitted past {args.retained_ratio:.0%})",
        flush=True,
    )

    specs = [
        SessionSpec(
            session_id=ctx.context_id,
            arrival_offset_s=i * args.inter_arrival_s,
            recover_on_arrival=(i % 2 == 0),
            turns=tuple(range(len(ctx.queries))),
        )
        for i, ctx in enumerate(contexts)
    ]
    ctx_map = {
        ctx.context_id: {
            "ctx": ctx,
            "prefix_ids": engine.tokenizer.encode(ctx.prefix_text, add_special_tokens=False),
            "suffix_ids": [engine.tokenizer.encode(q.prompt, add_special_tokens=False) for q in ctx.queries],
        }
        for ctx in contexts
    }

    summaries: list[dict[str, Any]] = []
    try:
        for cfg_name in configs:
            design_enum, slots = SERVICE_CONFIGS[cfg_name]
            rw_lock = ReadWriteRecoveryLock() if design_enum is RecoveryDesign.COPY_FIRST else None
            # Hold copy permits identical across all lock-free configs so 3 vs 8 varies ONLY session_slots.
            permit_pool = CopyPermitPool(args.copy_permits) if design_enum is RecoveryDesign.WEIRKV else None
            runner = OpenArrivalServiceRunner(design=cfg_name, session_slots=slots, slo_s=args.slo_s)

            for dev_idx in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(dev_idx)

            def _archive(spec: SessionSpec) -> dict[str, Any]:
                entry = ctx_map[spec.session_id]
                prefix_ids = entry["prefix_ids"]
                retained_len = int(round(len(prefix_ids) * args.retained_ratio))
                host_full, layer_devices = engine.prefill_to_pinned_archive(
                    prefix_ids, clear_cuda_cache=False
                )
                return {
                    "ctx": entry["ctx"],
                    "suffix_ids": entry["suffix_ids"],
                    "host_full": host_full,
                    "layer_devices": layer_devices,
                    "retained_pos": tuple(range(retained_len)),
                }

            def _turn(spec: SessionSpec, turn_idx: int, _payload: Any, state: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
                q = state["ctx"].queries[turn_idx]
                suffix_ids = state["suffix_ids"][turn_idx]
                res = engine.serve_request(
                    request_id=f"{cfg_name}-{spec.session_id}-t{turn_idx}",
                    design=design_enum,
                    host_full=state["host_full"],
                    retained_positions=state["retained_pos"],
                    layer_devices=state["layer_devices"],
                    suffix_ids=suffix_ids,
                    recover_on_arrival=spec.recover_on_arrival,
                    hook_registry=hooks,
                    rw_lock=rw_lock,
                    permit_pool=permit_pool,
                    decode_gate=None,  # Session-slot admission is enforced by OpenArrivalServiceRunner(slots).
                    check_fn=lambda toks: verify_tool_call(
                        engine.tokenizer.decode(toks, skip_special_tokens=True), q
                    ),
                    max_new_tokens=args.max_new_tokens,
                )
                ok = verify_tool_call(engine.tokenizer.decode(res.generated_tokens, skip_special_tokens=True), q)
                return ok, state

            block_res = runner.run_block(
                specs,
                archive_fn=_archive,
                turn_fn=_turn,
                cleanup_fn=lambda st: st.clear(),
            )
            peak_gib = max(
                torch.cuda.max_memory_allocated(i) / (1024 ** 3)
                for i in range(max(1, torch.cuda.device_count()))
            )
            n_correct = sum(1 for t in block_res.turns if t.correct)
            n_met_slo = sum(1 for t in block_res.turns if t.met_slo)
            row = {
                "config": cfg_name,
                "run_mode": run_mode,
                "recovery_mechanism": "lock_free" if design_enum is RecoveryDesign.WEIRKV else design_enum.value,
                "copy_permits": args.copy_permits if design_enum is RecoveryDesign.WEIRKV else None,
                "session_slots": slots,
                "n_sessions": block_res.n_sessions,
                "n_turns": block_res.n_turns,
                "n_correct": n_correct,
                "n_met_slo": n_met_slo,
                "mean_response_s": round(block_res.mean_response_s, 3),
                "goodput_per_s": round(block_res.goodput_per_s, 4),
                "peak_gib_per_gpu": round(peak_gib, 2),
                "wall_s": round(block_res.wall_s, 2),
            }
            summaries.append(row)
            print(json.dumps(row), flush=True)
    finally:
        hooks.uninstall()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "plan": plan,
                "context_integrity": {
                    "total_queries": total_q,
                    "intact_in_full": intact_q,
                    "omitted_updates": omitted_q,
                    "per_session": integrity_reports,
                },
                "summary": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved multi-turn service benchmark -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--sessions-per-block", type=int, default=16)
    ap.add_argument("--inter-arrival-s", type=float, default=12.4)
    ap.add_argument("--context-len", type=int, default=16634)
    ap.add_argument("--retained-ratio", type=float, default=0.75)
    ap.add_argument("--copy-permits", type=int, default=2, help="Shared copy-permit pool size m across lock-free configs.")
    ap.add_argument("--slo-s", type=float, default=120.0)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--configs", default="weirkv_k3,copy_first_4,no_lock_8")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--output", default="runs/multiturn_service.json")
    ap.add_argument("--enable-gpu", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    return run_benchmark(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
