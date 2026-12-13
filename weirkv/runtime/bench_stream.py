#!/usr/bin/env python3
"""Paired stream-per-request recovery-control benchmark (Table III & Fig. 7).

Evaluates lock-first, copy-first, no-lock, no-limit (m=2, k=inf), live rule-selected
limit (e.g., weirkv_k2 on the standalone engine), and fixed paper reference limit
(weirkv_k3, m=2, k=3) on identical stateful tool-call contexts whose tokens are budgeted
with the model's real tokenizer so zero RECORD/UPDATE entries are truncated.

Verifies:
  - 100% context integrity (all query fields intact in the archived prefix, with
    selected updates placed past retained_ratio so recovery is genuinely exercised).
  - Exact output & restored-position equivalence (`output_identical`) across designs.
  - Deterministic answer correctness (`target_answer_correct`) alongside recovery status.

Safe by default: pass `--enable-gpu` to execute on live CUDA GPUs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Callable, Sequence

from weirkv.concurrency import CopyPermitPool, FIFODecodeGate, ReadWriteRecoveryLock
from weirkv.runtime.attention_scorer import PermanentHookRegistry
from weirkv.runtime.decode_engine import RecoveryDesign, RequestRunResult, StreamDecodeEngine
from workloads.stateful_toolcall import (
    generate_stateful_context,
    verify_context_integrity,
    verify_tool_call,
)


DESIGN_SPECS: dict[str, tuple[RecoveryDesign, int | None, int | None]] = {
    "lock_first": (RecoveryDesign.LOCK_FIRST, None, None),
    "copy_first": (RecoveryDesign.COPY_FIRST, None, None),
    "no_lock": (RecoveryDesign.NO_LOCK, None, None),
    "no_limit": (RecoveryDesign.WEIRKV, 2, None),
    "weirkv_k2": (RecoveryDesign.WEIRKV, 2, 2),
    "weirkv_k3": (RecoveryDesign.WEIRKV, 2, 3),
    "limit_k4": (RecoveryDesign.WEIRKV, 2, 4),
    "limit_k2": (RecoveryDesign.WEIRKV, 2, 2),
}


def run_paired_trial_with_background(
    *,
    num_background: int,
    bg_fn: Callable[[int, threading.Event], None],
    target_fn: Callable[[], Any],
) -> tuple[Any, float]:
    """Run `target_fn` alongside `num_background` background workers, always signalling stop_bg on exit."""
    stop_bg = threading.Event()
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, num_background + 1)) as pool:
        bg_futs = [pool.submit(bg_fn, i, stop_bg) for i in range(num_background)]
        try:
            target_res = pool.submit(target_fn).result()
        finally:
            stop_bg.set()
            for fut in bg_futs:
                try:
                    fut.result()
                except Exception:
                    # Preserve the primary target exception if target_fn failed; otherwise re-raise below.
                    pass
    wall_s = time.perf_counter() - t0
    return target_res, wall_s


def run_benchmark(args: argparse.Namespace) -> int:
    designs = [d.strip() for d in args.designs.split(",") if d.strip()]
    offsets = [float(x) for x in args.arrival_offsets.split(",") if x.strip()]
    unknown = [d for d in designs if d not in DESIGN_SPECS]
    if unknown:
        raise ValueError(f"Unknown design(s): {unknown}. Valid: {sorted(DESIGN_SPECS)}")

    live_decision: dict[str, Any] | None = None
    if args.profile_decision:
        dec_path = Path(args.profile_decision)
        if dec_path.is_file():
            live_decision = json.loads(dec_path.read_text(encoding="utf-8"))

    plan = {
        "benchmark": "stream_recovery_control_table3",
        "model": args.model,
        "num_contexts": args.num_contexts,
        "context_tokens": args.context_len,
        "retained_ratio": args.retained_ratio,
        "corunning_clients": args.corunning,
        "arrival_offsets_s": offsets,
        "designs": designs,
        "max_new_tokens": args.max_new_tokens,
        "profile_decision_path": args.profile_decision,
        "live_rule_recommended_limit": (
            live_decision.get("recommended_limit") if live_decision is not None else None
        ),
        "paper_archive_reference_limit": 3,
        "output": args.output,
    }
    if not args.enable_gpu:
        print("[DRY-RUN] Stream-per-request benchmark plan (pass --enable-gpu to execute):")
        print(json.dumps(plan, indent=2))
        return 0

    import torch

    engine = StreamDecodeEngine.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    hooks = PermanentHookRegistry(engine.model)
    hooks.install()

    trials: list[dict[str, Any]] = []
    context_checks: list[dict[str, Any]] = []
    baseline_outputs: dict[tuple[int, float], tuple[tuple[int, ...], tuple[int, ...]]] = {}

    try:
        for ctx_idx in range(args.num_contexts):
            ctx = generate_stateful_context(
                ctx_idx,
                seed=args.seed,
                target_tokens=args.context_len,
                tokenizer=engine.tokenizer,
                retained_ratio=args.retained_ratio,
            )
            integrity = verify_context_integrity(
                ctx,
                tokenizer=engine.tokenizer,
                max_tokens=args.context_len,
                retained_ratio=args.retained_ratio,
            )
            context_checks.append(integrity)
            prefix_ids = engine.tokenizer.encode(ctx.prefix_text, add_special_tokens=False)
            assert len(prefix_ids) <= args.context_len, "Tokenizer-budgeted prefix exceeded context_len"
            retained_len = int(round(len(prefix_ids) * args.retained_ratio))
            retained_pos = tuple(range(retained_len))
            host_full, layer_devices = engine.prefill_to_pinned_archive(prefix_ids)
            q_suffixes = [engine.tokenizer.encode(q.prompt, add_special_tokens=False) for q in ctx.queries]

            for offset_s in offsets:
                for design_key in designs:
                    design_enum, m_permits, k_limit = DESIGN_SPECS[design_key]
                    rw_lock = ReadWriteRecoveryLock()
                    permit_pool = CopyPermitPool(m_permits)
                    decode_gate = FIFODecodeGate(k_limit)
                    bg_results: list[RequestRunResult] = []
                    bg_lock = threading.Lock()
                    bg_errors: list[BaseException] = []

                    def _bg_client(client_idx: int, stop_bg: threading.Event) -> None:
                        step = 0
                        rec_on_arr = (client_idx % 2 == 0)
                        try:
                            while not stop_bg.is_set():
                                q_i = (client_idx + step) % len(ctx.queries)
                                res = engine.serve_request(
                                    request_id=f"{design_key}-c{ctx_idx}-bg{client_idx}-s{step}",
                                    design=design_enum,
                                    host_full=host_full,
                                    retained_positions=retained_pos,
                                    layer_devices=layer_devices,
                                    suffix_ids=q_suffixes[q_i],
                                    recover_on_arrival=rec_on_arr,
                                    hook_registry=hooks,
                                    rw_lock=rw_lock,
                                    permit_pool=permit_pool,
                                    decode_gate=decode_gate,
                                    max_new_tokens=args.max_new_tokens,
                                )
                                with bg_lock:
                                    bg_results.append(res)
                                step += 1
                        except BaseException as exc:
                            with bg_lock:
                                bg_errors.append(exc)
                            raise

                    q0 = ctx.queries[0]

                    def _target_req() -> RequestRunResult:
                        if offset_s > 0.0:
                            time.sleep(offset_s)
                        return engine.serve_request(
                            request_id=f"{design_key}-c{ctx_idx}-d{offset_s}-target",
                            design=design_enum,
                            host_full=host_full,
                            retained_positions=retained_pos,
                            layer_devices=layer_devices,
                            suffix_ids=q_suffixes[0],
                            recover_on_arrival=False,
                            hook_registry=hooks,
                            rw_lock=rw_lock,
                            permit_pool=permit_pool,
                            decode_gate=decode_gate,
                            check_fn=lambda toks: verify_tool_call(
                                engine.tokenizer.decode(toks, skip_special_tokens=True), q0
                            ),
                            max_new_tokens=args.max_new_tokens,
                        )

                    target_res, wall_s = run_paired_trial_with_background(
                        num_background=args.corunning,
                        bg_fn=_bg_client,
                        target_fn=_target_req,
                    )
                    if bg_errors:
                        raise RuntimeError(f"Background client failed during {design_key}: {bg_errors[0]}") from bg_errors[0]

                    sig = (target_res.generated_tokens, target_res.restored_positions)
                    pair_key = (ctx_idx, offset_s)
                    if pair_key not in baseline_outputs:
                        baseline_outputs[pair_key] = sig
                    output_identical = (baseline_outputs[pair_key] == sig)
                    decoded_target = engine.tokenizer.decode(target_res.generated_tokens, skip_special_tokens=True)
                    target_answer_correct = verify_tool_call(decoded_target, q0)

                    peak_decode = (
                        rw_lock.reader_peak
                        if design_enum in (RecoveryDesign.LOCK_FIRST, RecoveryDesign.COPY_FIRST)
                        else decode_gate.stats.peak_active
                    )
                    all_lats = [target_res.total_s] + [r.total_s for r in bg_results]
                    trials.append(
                        {
                            "context_index": ctx_idx,
                            "offset_s": offset_s,
                            "design": design_key,
                            "policy_role": (
                                "live_rule_recommended"
                                if (live_decision is not None and k_limit == live_decision.get("recommended_limit"))
                                else ("paper_fixed_k3_reference" if design_key == "weirkv_k3" else "baseline")
                            ),
                            "target_s": round(target_res.total_s, 4),
                            "target_passed_first_check": target_res.passed_first_check,
                            "target_recovered": target_res.recovered,
                            "target_answer_correct": target_answer_correct,
                            "n_restored_positions": len(target_res.restored_positions),
                            "all_request_mean_s": round(statistics.mean(all_lats), 4),
                            "throughput_req_s": round(len(all_lats) / max(1e-9, wall_s), 4),
                            "peak_decode_concurrency": peak_decode,
                            "peak_copy_permits": permit_pool.stats.peak_active,
                            "output_identical": output_identical,
                        }
                    )
                    print(json.dumps(trials[-1]), flush=True)
    finally:
        hooks.uninstall()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "plan": plan,
                "context_integrity": context_checks,
                "live_profile_decision": live_decision,
                "trials": trials,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved stream control benchmark -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--num-contexts", type=int, default=2)
    ap.add_argument("--context-len", type=int, default=16634)
    ap.add_argument("--retained-ratio", type=float, default=0.75)
    ap.add_argument("--corunning", type=int, default=7)
    ap.add_argument("--arrival-offsets", default="0.0,5.0,20.0")
    ap.add_argument("--designs", default="no_limit,weirkv_k3")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--profile-decision", default=None, help="Optional path to live decision.json from `weirkv profile stream`.")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--output", default="runs/stream_control.json")
    ap.add_argument("--enable-gpu", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    return run_benchmark(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
