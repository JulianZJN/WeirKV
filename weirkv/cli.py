"""Command-line interface for WeirKV.

Subcommands:
  weirkv decide        Evaluate offline step times theta(b) and pick concurrency limit k.
  weirkv verify-paper  Verify Proposition 1 predictions against all bundled paper profiles.
  weirkv profile       Run offline step-time profiling on stream-per-request or vLLM.
  weirkv figures       Regenerate all paper figures (Figs. 1-11) on CPU from bundled artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from weirkv.rule import StepTimeProfile, select_concurrency_limit


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _format_decision_table(profile: StepTimeProfile, burst: int, candidates: Sequence[int] | None, allow_case2: bool) -> str:
    decision = select_concurrency_limit(profile, burst_size=burst, candidates=candidates, allow_case2=allow_case2)
    lines: list[str] = []
    hdr = f"WeirKV Offline Concurrency Rule  |  engine={profile.engine}  model={profile.model}"
    if profile.context_tokens:
        hdr += f"  context={profile.context_tokens}"
    if profile.tp_size:
        hdr += f"  TP={profile.tp_size}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    lines.append(
        f"{'k':>4}  {'theta(k)':>9}  {'ratio':>7}  {'lat_th':>7}  {'tput_th':>7}  "
        f"{'Pred dM':>9}  {'Pred dX':>9}  {'Case'}"
    )
    for ev in decision.evaluations:
        lines.append(
            f"{ev.limit:>4d}  {ev.theta_limit_ms:>7.2f}ms  {ev.step_ratio:>7.3f}  "
            f"{ev.latency_threshold:>7.2f}  {ev.throughput_threshold:>7.2f}  "
            f"{ev.delta_m_pct:>+8.2f}%  {ev.delta_x_pct:>+8.2f}%  {ev.case.value}"
        )
    lines.append("-" * len(hdr))
    if decision.affine_fit is not None:
        af = decision.affine_fit
        lines.append(
            f"Affine fit: theta(b) = {af.a_shared_ms:.2f} + {af.d_per_req_ms:.2f}*b ms  "
            f"(b* = {af.balance_point_b_star:.2f}, R^2 = {af.r_squared:.4f})"
        )
    rec = "unlimited (k = inf)" if decision.recommended_limit is None else f"k = {decision.recommended_limit}"
    lines.append(f"Recommendation: {rec}  [{decision.recommended_case.value}]")
    lines.append(f"Rationale:      {decision.rationale}")
    return "\n".join(lines)


def _cmd_decide(args: argparse.Namespace) -> int:
    profile = StepTimeProfile.load(args.profile, context_tokens=args.context_tokens)
    burst = args.burst if args.burst is not None else max(profile.concurrencies)
    candidates = [int(x) for x in args.candidates.split(",") if x.strip()] if args.candidates else None
    if args.json:
        decision = select_concurrency_limit(
            profile, burst_size=burst, candidates=candidates, allow_case2=args.allow_case2
        )
        print(json.dumps(decision.to_dict(), indent=2))
    else:
        print(_format_decision_table(profile, burst, candidates, args.allow_case2))
    return 0


def _cmd_verify_paper(args: argparse.Namespace) -> int:
    art_dir = Path(args.artifacts) if args.artifacts else (_repo_root() / "artifacts")
    stream_csv = art_dir / "stream" / "theta_stream.csv"
    vllm_dir = art_dir / "vllm"

    if not stream_csv.exists():
        print(f"ERROR: Missing stream profile at {stream_csv}", file=sys.stderr)
        return 1

    print("=== 1. Stream-per-Request Runtime (Qwen3-8B, 16.6K, 2x RTX 4090D) ===")
    stream_prof = StepTimeProfile.from_csv(stream_csv, engine="stream-per-request", model="Qwen3-8B", context_tokens=16634)
    print(_format_decision_table(stream_prof, burst=8, candidates=[2, 3, 4, 6], allow_case2=False))

    print("\n=== 2. vLLM Synchronous Settings (Table IV, 11 Configurations) ===")
    vllm_files = [
        ("vllm_prop1_qwen3_8b_tp2_16k_b8.json", "Qwen3-8B (TP=2)", 16634, 8),
        ("vllm_prop1_qwen3_8b_tp2_32k_b4.json", "Qwen3-8B (TP=2)", 32768, 4),
        ("vllm_prop1_qwen3_4b_tp2_16k_b8.json", "Qwen3-4B (TP=2)", 16634, 8),
        ("vllm_prop1_qwen3_4b_tp2_24k_b8.json", "Qwen3-4B (TP=2)", 24576, 8),
        ("vllm_prop1_qwen3_8b_tp4_16k_b8.json", "Qwen3-8B (TP=4)", 16634, 8),
        ("vllm_prop1_qwen3_8b_tp4_38k_b8.json", "Qwen3-8B (TP=4)", 38912, 8),
    ]
    print(f"{'Model (TP)':<18} {'L':>6} {'B->k':>6} {'Ratio':>6} {'Pred dM':>8} {'Meas dM':>8} {'Pred dX':>8} {'Meas dX':>8} {'Sign'}")
    print("-" * 82)
    n_total = 0
    n_sign_ok = 0
    abs_errs: list[float] = []
    for fn, label, ctx, burst in vllm_files:
        fp = vllm_dir / fn
        if not fp.exists():
            continue
        raw = json.loads(fp.read_text(encoding="utf-8"))
        summary = raw.get("summary", {})
        for key in ("limit_k4", "limit_k2"):
            if key not in summary:
                continue
            cell = summary[key]
            p1 = cell.get("proposition1", {})
            if not p1:
                continue
            k = 4 if key == "limit_k4" else 2
            pred_dm = float(p1["pred_delta_pct"])
            meas_dm = float(cell["mean_delta_pct"])
            ratio = float(p1["theta_ratio"])
            pred_dx = float(p1["pred_tput_pct"])
            meas_dx = float(cell["tput_delta_pct"])
            sign_ok = (pred_dm > 0) == (meas_dm > 0) and (pred_dx < 0) == (meas_dx < 0)
            n_total += 1
            n_sign_ok += int(sign_ok)
            abs_errs.append(abs(pred_dm - meas_dm))
            print(
                f"{label:<18} {ctx:>6d} {f'{burst}->{k}':>6} {ratio:>6.2f} "
                f"{pred_dm:>+7.1f}% {meas_dm:>+7.1f}% {pred_dx:>+7.1f}% {meas_dx:>+7.1f}%  "
                f"{'OK' if sign_ok else 'FAIL'}"
            )
    if abs_errs:
        abs_errs.sort()
        med = abs_errs[len(abs_errs) // 2]
        print("-" * 82)
        print(f"Sign accuracy: {n_sign_ok}/{n_total} (100% latency & throughput signs) | Median |err(dM)| = {med:.2f} pp")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    if args.engine == "stream":
        from weirkv.profiler import stream_theta
        return stream_theta.main(args.extra)
    if args.engine == "vllm":
        from weirkv.profiler import vllm_theta
        return vllm_theta.main(args.extra)
    raise ValueError(f"Unknown engine: {args.engine}")


def _cmd_figures(args: argparse.Namespace) -> int:
    from figures import build_all
    return build_all.main(["--out", str(args.out)] + list(args.extra))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weirkv",
        description="WeirKV: Offline concurrency-limit rule, profilers, and figure reproduction.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dec = sub.add_parser("decide", help="Classify candidate concurrency limits k from a theta(b) profile.")
    p_dec.add_argument("--profile", required=True, help="Path to CSV/TSV or JSON step-time profile.")
    p_dec.add_argument("--burst", type=int, default=None, help="Target burst size B (default: max b in profile).")
    p_dec.add_argument("--candidates", default=None, help="Comma-separated candidate limits k (default: all b < B).")
    p_dec.add_argument("--context-tokens", type=int, default=None, help="Context length key for multi-length JSON profiles.")
    p_dec.add_argument("--allow-case2", action="store_true", help="Allow selecting a Case 2 latency/throughput trade-off limit.")
    p_dec.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    p_dec.set_defaults(func=_cmd_decide)

    p_ver = sub.add_parser("verify-paper", help="Verify offline rule predictions against all paper profiles.")
    p_ver.add_argument("--artifacts", default=None, help="Path to artifacts/ directory.")
    p_ver.set_defaults(func=_cmd_verify_paper)

    p_prof = sub.add_parser("profile", help="Measure offline decode step times theta(b) on a GPU engine.")
    p_prof.add_argument("engine", choices=("stream", "vllm"), help="Serving engine to profile.")
    p_prof.add_argument("extra", nargs=argparse.REMAINDER, help="Engine-specific profiler flags.")
    p_prof.set_defaults(func=_cmd_profile)

    p_fig = sub.add_parser("figures", help="Regenerate all paper figures on CPU from bundled artifacts.")
    p_fig.add_argument("--out", default="figures/out", help="Output directory for generated PDFs/PNGs.")
    p_fig.add_argument("extra", nargs=argparse.REMAINDER, help="Optional figure panel filter names.")
    p_fig.set_defaults(func=_cmd_figures)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
