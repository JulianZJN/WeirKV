#!/usr/bin/env python3
"""Publication-grade CPU figure pipeline for WeirKV (Tufte / Nature / OSDI editorial style).

Pure white backgrounds, real Regular/Bold/Italic typography, crisp hairline structure,
and zero decorative SaaS chrome.

Generates:
  - figures/out/fig_motivation_and_arrival.{pdf,png}
  - figures/out/fig7_stream_control.{pdf,png}
  - figures/out/fig8_vllm_eval.{pdf,png}
  - figures/out/fig10_11_cross_and_service.{pdf,png}
  - With `--update-readme-assets`:
      docs/assets/weirkv_mechanism.png   (horizontal execution-timeline swimlane schematic)
      docs/assets/weirkv_results.png     (3-panel headline results strip)
      docs/assets/weirkv_vllm_rule.png   (2x2 Proposition 1 & vLLM evaluation grid)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from figures.style import (
    AXIS,
    BG,
    BLUE,
    BLUE_LIGHT,
    INK,
    INK_MUTE,
    INK_SUB,
    OCHRE,
    RULE,
    SAGE,
    STONE_1,
    STONE_2,
    STONE_3,
    VERMILION,
    apply_style,
    style_axes,
    title_with_sub,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _save(fig: plt.Figure, out_dir: Path, stem: str, *, also_png: Path | None = None, dpi: int = 260) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.10, facecolor=BG, metadata={"CreationDate": None})
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.10, facecolor=BG)
    if also_png is not None:
        also_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(also_png, dpi=dpi, bbox_inches="tight", pad_inches=0.10, facecolor=BG)
    plt.close(fig)


# =============================================================================
# 1. Execution-Timeline Mechanism Schematic (docs/assets/weirkv_mechanism.png)
# =============================================================================

def plot_mechanism_timeline(out_png: Path) -> None:
    """Crisp OSDI/Distill-style horizontal execution swimlane comparing all 4 designs.

    Visualizes real GPU sharing structure for 8 requests (R1-R4 recovering, A & N1-N3
    decoding directly) alongside measured Table III latency, throughput, and copy memory.
    """
    fig = plt.figure(figsize=(11.8, 4.75), facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 11.8)
    ax.set_ylim(0.0, 4.75)
    ax.axis("off")

    # Column geometry
    x_label = 0.15
    x_t0 = 1.95
    x_t1 = 8.45
    x_met = 8.80

    # Top title + concise legend row (pure typography + tiny flat color swatches)
    ax.text(x_label, 4.48, "How Recovery Control Shapes Shared-GPU Execution", fontsize=12.0, fontweight="bold", color=INK, va="center")
    ax.text(x_label, 4.19, "Eight concurrent requests on Qwen3-8B (16.6K): R1–R4 recover on arrival; A and N1–N3 need no recovery.",
            fontsize=8.6, color=INK_SUB, va="center")

    # Legend swatches along the right header
    leg_items = [
        (5.45, STONE_2, "Wait (lock / queue)"),
        (6.95, OCHRE, "H2D copy"),
        (7.90, VERMILION, "Selection (locked / free)"),
        (9.68, BLUE, "Decode (fast / slow)"),
    ]
    # Place legend cleanly in one hairline strip below subtitle
    y_leg = 3.86
    sw_x = x_label
    swatches = [
        (STONE_1, AXIS, "Wait (lock / FIFO)"),
        ("#D4A359", "none", "H2D copy"),
        (VERMILION, "none", "Locked selection"),
        (SAGE, "none", "No-lock selection"),
        (STONE_3, "none", "8-way decode (328 ms/tok)"),
        (BLUE, "none", "3-way decode (111 ms/tok)"),
    ]
    for fc, ec, lbl in swatches:
        ax.add_patch(Rectangle((sw_x, y_leg - 0.065), 0.16, 0.13, facecolor=fc, edgecolor=ec if ec != "none" else fc, linewidth=0.6))
        ax.text(sw_x + 0.22, y_leg, lbl, fontsize=7.5, color=INK_SUB, va="center")
        sw_x += 0.36 + len(lbl) * 0.063

    # Header hairline + column titles
    ax.plot([x_label, 11.65], [3.62, 3.62], color=INK, linewidth=0.9)
    ax.text(x_label, 3.43, "DESIGN", fontsize=7.5, fontweight="bold", color=INK_MUTE, va="center")
    ax.text(x_t0, 3.43, "GPU EXECUTION TIMELINE  (R: recovering  ·  A, N: decoding)", fontsize=7.5, fontweight="bold", color=INK_MUTE, va="center")
    ax.text(x_met, 3.43, "ALL-REQ", fontsize=7.5, fontweight="bold", color=INK_MUTE, va="center")
    ax.text(x_met + 0.96, 3.43, "TPUT", fontsize=7.5, fontweight="bold", color=INK_MUTE, va="center")
    ax.text(x_met + 1.88, 3.43, "COPY / GPU", fontsize=7.5, fontweight="bold", color=INK_MUTE, va="center")
    ax.plot([x_label, 11.65], [3.28, 3.28], color=RULE, linewidth=0.7)

    # Helper to draw crisp rectangular timeline blocks
    def block(x0: float, x1: float, y: float, h: float, fc: str, text: str = "", tc: str = "#FFFFFF", ec: str = "none", lw: float = 0.0, fs: float = 7.0) -> None:
        ax.add_patch(Rectangle((x0, y), x1 - x0, h, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3))
        if text:
            ax.text((x0 + x1) / 2.0, y + h / 2.0, text, fontsize=fs, fontweight="bold" if tc == "#FFFFFF" else "normal",
                    color=tc, ha="center", va="center", zorder=4)

    rows = [
        ("Lock-first", "exclusive copy + select", 2.58, "38.1 s", "0.171 /s", "0.86 GiB", False),
        ("Copy-first", "exclusive select only", 1.80, "38.0 s", "0.178 /s", "6.85 GiB", False),
        ("No-lock", "unbounded concurrency", 1.02, "38.2 s", "0.185 /s", "6.00 GiB", False),
        ("WeirKV", "m = 2 permits, k = 3 FIFO", 0.22, "30.7 s", "0.209 /s", "1.71 GiB", True),
    ]

    bh = 0.22  # lane height
    gap = 0.06

    for idx, (name, sub, y_base, lat_s, tput_s, mem_s, is_hero) in enumerate(rows):
        if is_hero:
            # Subtle ultra-light tint band + crisp Prussian blue left marker line
            ax.add_patch(Rectangle((x_label - 0.05, y_base - 0.08), 11.55, 0.72, facecolor="#F4F7FA", edgecolor="none", zorder=0))
            ax.plot([x_label - 0.05, x_label - 0.05], [y_base - 0.08, y_base + 0.64], color=BLUE, linewidth=2.6, zorder=2)

        ax.text(x_label + 0.06, y_base + 0.37, name, fontsize=9.4, fontweight="bold", color=BLUE if is_hero else INK, va="center")
        ax.text(x_label + 0.06, y_base + 0.14, sub, fontsize=7.5, color=INK_SUB, va="center")

        y_top = y_base + 0.30
        y_bot = y_base + 0.02

        if name == "Lock-first":
            # Top lane R1..R4: serialized copy+select inside lock, then slow 8-way decode
            cx = x_t0
            for j in range(4):
                block(cx, cx + 0.24, y_top, bh, "#D4A359")
                block(cx + 0.24, cx + 0.44, y_top, bh, VERMILION)
                cx += 0.44
            block(cx, x_t1 - 0.10, y_top, bh, STONE_3, "R1–R4 decode in 8-way group (slow)", fs=6.9)
            # Bottom lane A, N1..N3: blocked waiting for lock, then slow 8-way decode
            block(x_t0, cx, y_bot, bh, STONE_1, "blocked behind lock", tc=INK_SUB, ec=STONE_2, lw=0.6, fs=6.8)
            block(cx, x_t1 - 0.10, y_bot, bh, STONE_3, "A, N1–N3 decode in 8-way group", fs=6.9)

        elif name == "Copy-first":
            # Top lane R1..R4: concurrent copies (6.85 GiB), then wait for closed group, select, then late 8-way
            block(x_t0, x_t0 + 0.72, y_top, bh, "#D4A359", "all copy", tc=INK, fs=6.8)
            block(x_t0 + 0.72, x_t0 + 2.55, y_top, bh, STONE_1, "wait for closed group", tc=INK_SUB, ec=STONE_2, lw=0.6, fs=6.8)
            block(x_t0 + 2.55, x_t0 + 3.25, y_top, bh, VERMILION, "select", fs=6.8)
            block(x_t0 + 3.25, x_t1 - 0.15, y_top, bh, STONE_3, "R1–R4 + late arrivals (slow)", fs=6.8)
            # Bottom lane A, N1..N3: start early in closed 4-group; late arrivals stall behind lock
            block(x_t0, x_t0 + 2.55, y_bot, bh, "#5B7898", "A, N1–N3 (closed group of 4)", fs=6.8)
            block(x_t0 + 2.55, x_t0 + 3.25, y_bot, bh, STONE_1, "wait", tc=INK_SUB, ec=STONE_2, lw=0.6, fs=6.6)
            block(x_t0 + 3.25, x_t1 - 0.15, y_bot, bh, STONE_2, "late arrivals shifted into peak contention", tc=INK, fs=6.7)

        elif name == "No-lock":
            # Concurrent copy + free selection, then all 8 decode together at full contention
            block(x_t0, x_t0 + 0.72, y_top, bh, "#D4A359", "all copy", tc=INK, fs=6.8)
            block(x_t0 + 0.72, x_t0 + 1.05, y_top, bh, SAGE, "sel", tc="#FFFFFF", fs=6.6)
            block(x_t0 + 1.05, x_t1 - 0.12, y_top, bh, STONE_3, "all 8 requests decode simultaneously (328 ms/tok)", fs=6.9)
            block(x_t0, x_t1 - 0.55, y_bot, bh, STONE_3, "A, N1–N3 enter immediately, slowed by 8-way bandwidth contention", fs=6.8)

        else:
            # WeirKV: m=2 permits pace copies, no-lock select, FIFO k=3 fast waves finishing early!
            block(x_t0, x_t0 + 0.52, y_top, bh, "#D4A359", "m=2", tc=INK, fs=6.8)
            block(x_t0 + 0.52, x_t0 + 0.76, y_top, bh, SAGE, "", fs=6.5)
            block(x_t0 + 0.76, x_t0 + 1.28, y_top, bh, "#D4A359", "m=2", tc=INK, fs=6.8)
            block(x_t0 + 1.28, x_t0 + 1.52, y_top, bh, SAGE, "", fs=6.5)
            block(x_t0 + 1.52, x_t0 + 2.45, y_top, bh, STONE_1, "FIFO", tc=INK_SUB, ec=STONE_2, lw=0.6, fs=6.7)
            block(x_t0 + 2.45, x_t0 + 4.35, y_top, bh, BLUE, "Wave 2  (k = 3 fast)", fs=7.0)
            block(x_t0 + 4.35, x_t0 + 5.20, y_top, bh, BLUE_LIGHT, "tail", tc=BLUE, ec=BLUE, lw=0.6, fs=6.8)
            # Bottom lane: Wave 1 starts immediately at k=3 fast step time
            block(x_t0, x_t0 + 2.45, y_bot, bh, BLUE, "Wave 1: A, N1–N2  (k = 3, 111 ms/tok)", fs=7.0)
            block(x_t0 + 2.45, x_t0 + 4.35, y_bot, bh, BLUE, "Wave 2: N3, R1–R2  (k = 3)", fs=7.0)
            # Crisp finish marker
            x_end = x_t0 + 5.20
            ax.plot([x_end, x_end], [y_base - 0.02, y_base + 0.58], color=BLUE, linestyle="--", linewidth=0.9, zorder=5)
            ax.text(x_end + 0.10, y_base + 0.28, "burst clears\nearlier", fontsize=7.6, style="italic", color=BLUE, va="center", linespacing=1.25)

        # Right-hand measured metrics columns
        ax.text(x_met, y_base + 0.30, lat_s, fontsize=9.2, fontweight="bold" if is_hero else "normal",
                color=BLUE if is_hero else INK, va="center")
        ax.text(x_met + 0.96, y_base + 0.30, tput_s, fontsize=8.8, fontweight="bold" if is_hero else "normal",
                color=BLUE if is_hero else INK_SUB, va="center")
        ax.text(x_met + 1.88, y_base + 0.30, mem_s, fontsize=8.8, fontweight="bold" if is_hero else "normal",
                color=BLUE if is_hero else (VERMILION if float(mem_s.split()[0]) > 5.0 else INK_SUB), va="center")
        if is_hero:
            ax.text(x_met, y_base + 0.08, "−19.6%", fontsize=7.6, fontweight="bold", color=BLUE, va="center")
            ax.text(x_met + 0.96, y_base + 0.08, "+13.0%", fontsize=7.6, fontweight="bold", color=BLUE, va="center")
            ax.text(x_met + 1.88, y_base + 0.08, "4.0× smaller", fontsize=7.6, fontweight="bold", color=BLUE, va="center")

        if idx < len(rows) - 1:
            ax.plot([x_label, 11.65], [y_base - 0.12, y_base - 0.12], color=RULE, linewidth=0.65)

    ax.plot([x_label, 11.65], [0.06, 0.06], color=INK, linewidth=0.9)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=260, bbox_inches="tight", pad_inches=0.08, facecolor=BG)
    plt.close(fig)


# =============================================================================
# 2. Headline 3-Panel Editorial Results Strip (docs/assets/weirkv_results.png)
# =============================================================================

def plot_readme_results(art: Path, out_png: Path) -> None:
    """Clean 3-panel Nature/DeepSeek-style results strip on pure white (zero cards/pills)."""
    t3 = {d["design"]: d for d in _read_json(art / "stream/table3_stream_control.json")["designs"]}
    t5 = _read_json(art / "vllm/table5_vllm_recovery.json")["workloads"]
    svc = {(r["load"].split()[0], r["design"]): r for r in _read_json(art / "service/service_six_blocks.json")["summary"]}

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.65), facecolor=BG)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.80, bottom=0.16, wspace=0.30)

    # Panel A: Stream-per-Request (Table III)
    ax = axes[0]
    style_axes(ax, grid="y")
    s_items = [
        ("Lock-\nfirst", t3["lock_first"]["all_request_mean_s"], STONE_1, INK_SUB),
        ("Copy-\nfirst", t3["copy_first"]["all_request_mean_s"], STONE_1, INK_SUB),
        ("No\nlimit", t3["no_limit"]["all_request_mean_s"], STONE_2, INK_SUB),
        ("WeirKV\n(k = 3)", t3["weirkv_k3"]["all_request_mean_s"], BLUE, BLUE),
    ]
    xs = np.arange(4)
    vals = [x[1] for x in s_items]
    cols = [x[2] for x in s_items]
    ax.bar(xs, vals, width=0.56, color=cols, edgecolor="none", zorder=3)
    for i, (_, v, _, tc) in enumerate(s_items):
        ax.text(i, v + 0.85, f"{v:.1f} s", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold" if i == 3 else "normal", color=tc)
    # Clean Tufte reference bracket from No limit (38.2) to WeirKV (30.7)
    ax.plot([2.28, 3.0, 3.0], [38.2, 38.2, 33.4], color=BLUE, linewidth=0.9, linestyle=":", zorder=4)
    ax.text(3.0, 40.2, "−19.6% latency\n+13.0% throughput", ha="center", va="bottom",
            fontsize=8.0, fontweight="bold", color=BLUE, linespacing=1.22)
    ax.set_xticks(xs)
    ax.set_xticklabels([x[0] for x in s_items])
    ax.set_ylim(0, 48.0)
    ax.set_ylabel("All-request mean latency (s)")
    title_with_sub(ax, "A. Stream Runtime (Qwen3-8B)", "16.6K context, 8 concurrent streams · Lower is better")

    # Panel B: vLLM Copy Memory Reduction (Table V)
    ax = axes[1]
    style_axes(ax, grid="y")
    wls = ["Stateful\n16.6K (B=8)", "Stateful\n32.8K (B=4)", "OpenHands\n(B=8)"]
    full_mem = [next(d["copy_mib_per_gpu"] for d in w["designs"] if d["design"] == "full_prefix_copy") / 1024.0 for w in t5]
    weir_mem = [next(d["copy_mib_per_gpu"] for d in w["designs"] if d["design"] == "weirkv") / 1024.0 for w in t5]
    x = np.arange(3)
    bw = 0.34
    ax.bar(x - bw / 2 - 0.015, full_mem, bw, color=STONE_1, edgecolor="none", zorder=3, label="Full-prefix copy")
    ax.bar(x + bw / 2 + 0.015, weir_mem, bw, color=BLUE, edgecolor="none", zorder=3, label="WeirKV (omitted slice)")
    for i in range(3):
        ax.text(i - bw / 2 - 0.015, full_mem[i] + 0.05, f"{full_mem[i]:.2f}", ha="center", va="bottom", fontsize=7.9, color=INK_SUB)
        ax.text(i + bw / 2 + 0.015, weir_mem[i] + 0.05, f"{weir_mem[i]:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=BLUE)
        ax.text(i + bw / 2 + 0.015, weir_mem[i] + 0.25, "−70%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(wls)
    ax.set_ylim(0, 2.85)
    ax.set_ylabel("Copy buffer per GPU (GiB)")
    ax.legend(loc="upper right", fontsize=8.0)
    title_with_sub(ax, "B. vLLM Recovery Copy Memory", "Omitted-slice transfer · Latency within +1.6–3.7%")

    # Panel C: High-Load 4-Turn Agent Service (Fig. 11)
    ax = axes[2]
    style_axes(ax, grid="y")
    m_items = [
        ("No-lock\n(8 slots)", svc[("High", "no_lock_8")], STONE_1, INK_SUB),
        ("Copy-first\n(4 slots)", svc[("High", "copy_first_4")], STONE_2, INK_SUB),
        ("WeirKV\n(k = 3)", svc[("High", "weirkv_k3")], BLUE, BLUE),
    ]
    xm = np.arange(3)
    for i, (_, r, col, tc) in enumerate(m_items):
        ax.bar(i, r["mean_response_s"], width=0.50, color=col, edgecolor="none", zorder=3)
        ax.errorbar(i, r["mean_response_s"], yerr=r["response_se_s"], fmt="none",
                    ecolor=BLUE if i == 2 else INK_SUB, elinewidth=1.0, capsize=3.0, zorder=5)
        ax.text(i, r["mean_response_s"] + r["response_se_s"] + 2.8, f"{r['mean_response_s']:.1f} s",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold" if i == 2 else "normal", color=tc)
    ax.text(2.42, 165.0, "−14.6% response time", ha="right", va="bottom", fontsize=8.2, fontweight="bold", color=BLUE)
    ax.text(2.42, 154.0, "+22.2% goodput  ·  −31% peak GPU mem", ha="right", va="bottom", fontsize=7.6, color=INK_SUB)
    ax.set_xticks(xm)
    ax.set_xticklabels([x[0] for x in m_items])
    ax.set_ylim(0, 182.0)
    ax.set_ylabel("Mean session response (s)")
    title_with_sub(ax, "C. High-Load 4-Turn Agent Service", "Open arrival (12.4 s), 6 paired blocks · ±1 SE")

    # Subtle vertical editorial hairlines separating the three panels
    for frac in (0.352, 0.676):
        fig.add_artist(Line2D([frac, frac], [0.10, 0.88], transform=fig.transFigure, color=RULE, linewidth=0.75))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=260, bbox_inches="tight", pad_inches=0.10, facecolor=BG)
    plt.close(fig)


# =============================================================================
# 3. 2x2 Offline Rule & vLLM Evaluation Figure (Fig. 8 & docs/assets/weirkv_vllm_rule.png)
# =============================================================================

def plot_vllm_eval(art: Path, out: Path, *, readme_png: Path | None = None) -> None:
    """Clean 2x2 Nature/DeepSeek-style evaluation figure on pure white."""
    vllm_files = [
        ("vllm_prop1_qwen3_8b_tp2_16k_b8.json", "Qwen3-8B (TP=2)", BLUE, "o"),
        ("vllm_prop1_qwen3_8b_tp2_32k_b4.json", "Qwen3-8B (TP=2)", BLUE, "o"),
        ("vllm_prop1_qwen3_4b_tp2_16k_b8.json", "Qwen3-4B (TP=2)", VERMILION, "s"),
        ("vllm_prop1_qwen3_4b_tp2_24k_b8.json", "Qwen3-4B (TP=2)", VERMILION, "s"),
        ("vllm_prop1_qwen3_8b_tp4_16k_b8.json", "Qwen3-8B (TP=4)", OCHRE, "^"),
        ("vllm_prop1_qwen3_8b_tp4_38k_b8.json", "Qwen3-8B (TP=4)", OCHRE, "^"),
    ]
    t5 = _read_json(art / "vllm/table5_vllm_recovery.json")["workloads"]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.0), facecolor=BG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.91, bottom=0.08, wspace=0.26, hspace=0.40)

    # (a) Proposition 1 universal curve vs 11 measured vLLM cells
    ax = axes[0, 0]
    style_axes(ax, grid="both", left_spine=True, zero_line=True)
    ax.set_xlim(0.62, 1.12)
    ax.set_ylim(-14, 58)
    ax.axvline(1.0, color=STONE_3, linestyle=":", linewidth=1.0, zorder=2)

    rho_curve = np.linspace(0.63, 1.11, 160)
    ax.plot(rho_curve, (1.0 / rho_curve - 1.0) * 100.0, color=INK, linewidth=1.6, zorder=3, label="Proposition 1 ($1/\\rho_n - 1$)")
    seen: set[str] = set()
    for fn, lab, col, mk in vllm_files:
        raw = _read_json(art / "vllm" / fn)
        for key in ("limit_k4", "limit_k2"):
            if key not in raw["summary"]:
                continue
            c = raw["summary"][key]
            p1 = c["proposition1"]
            rho = p1["theta_ratio"] / p1["threshold"]
            dm = c["mean_delta_pct"]
            lbl = lab if lab not in seen else None
            seen.add(lab)
            ax.scatter(rho, dm, color=col, marker=mk, s=46, edgecolor=BG, linewidth=0.75, zorder=5, label=lbl)

    ax.text(0.64, 17.5, "Case 3: limit hurts", fontsize=8.2, style="italic", color=VERMILION, ha="left", va="bottom")
    ax.text(1.015, 7.5, "Case 2:\nlimit helps", fontsize=8.0, style="italic", color=BLUE, ha="left", va="bottom", linespacing=1.18)
    ax.text(0.64, -9.8, "11/11 signs exact  ·  0.58 pp median error", fontsize=8.2, fontweight="bold", color=INK)
    ax.set_xlabel("Normalized step-time ratio $\\rho_n$")
    ax.set_ylabel("All-request mean latency $\\Delta M$ (%)")
    ax.legend(loc="upper right", fontsize=8.0)
    title_with_sub(ax, "(a) Proposition 1 Across 11 vLLM Settings", "Measured TP=2/4 synchronous bursts follow closed-form curve")

    # (b) Recovery latency overhead vs rejected fixed limits
    ax = axes[0, 1]
    style_axes(ax, grid="y", zero_line=True)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0, 96)
    wls = ["Stateful 16.6K\n(B = 8)", "Stateful 32.8K\n(B = 4)", "OpenHands\n(B = 8)"]
    designs_b = [
        ("weirkv", "WeirKV ($k=\\infty$)", BLUE),
        ("full_prefix_copy", "Full-prefix copy", STONE_1),
        ("full_prefix_limit_k4", "Fixed limit $k=4$", OCHRE),
        ("full_prefix_limit_k2", "Fixed limit $k=2$", VERMILION),
    ]
    bw = 0.18
    for j, (dkey, lab, col) in enumerate(designs_b):
        for i, wl in enumerate(t5):
            m = {r["design"]: r["delta_vs_no_recovery_pct"] for r in wl["designs"]}
            if dkey not in m:
                continue
            val = m[dkey]
            xi = i + (j - 1.5) * (bw + 0.015)
            ax.bar(xi, val, bw, color=col, edgecolor="none", zorder=3, label=lab if i == 0 else None)
            if dkey == "weirkv":
                ax.text(xi, val + 1.8, f"+{val:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=BLUE)
            elif dkey == "full_prefix_limit_k2":
                ax.text(xi, val + 1.8, f"+{val:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=VERMILION)
    ax.set_xticks(range(3))
    ax.set_xticklabels(wls)
    ax.set_ylabel("Latency overhead vs. no recovery (%)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.9)
    title_with_sub(ax, "(b) Recovery Overhead vs. Rejected Limits", "WeirKV avoids 7–71% queueing penalties from static limits")

    # (c) Target latency across arrival offsets (direct end-of-line labels)
    ax = axes[1, 0]
    style_axes(ax, grid="y", left_spine=True)
    w16 = {r["design"]: r for r in t5[0]["designs"]}
    offs = ["0.0s", "1.5s", "3.5s"]
    ax.set_xlim(-0.15, 2.72)
    ax.set_ylim(3.2, 13.0)
    specs_c = [
        ("full_prefix_limit_k2", "Fixed limit k = 2", VERMILION, "o", "-", 1.7, 0.0),
        ("full_prefix_limit_k4", "Fixed limit k = 4", OCHRE, "D", "-.", 1.5, 0.0),
        ("weirkv", "WeirKV (k = ∞)", BLUE, "^", "-", 2.0, 0.25),
        ("no_recovery", "No recovery", STONE_3, "s", "--", 1.3, -0.35),
    ]
    for key, lab, col, mk, ls, lw, dy_lbl in specs_c:
        ys = [w16[key]["target_by_offset_s"][o] for o in offs]
        ax.plot([0, 1, 2], ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2,
                markeredgecolor=BG, markeredgewidth=0.6, zorder=4 if key == "weirkv" else 3)
        ax.text(2.07, ys[-1] + dy_lbl, lab, color=col, fontsize=8.0,
                fontweight="bold" if key == "weirkv" else "normal", va="center", ha="left")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["0.0 s\n(simultaneous)", "1.5 s\n(mid-burst)", "3.5 s\n(late arrival)"])
    ax.set_ylabel("Target request latency (s)")
    title_with_sub(ax, "(c) Target Latency Across Arrival Offsets", "WeirKV tracks the no-recovery floor across all arrival phases")

    # (d) Co-running ITL smoothness: WeirKV vs Recompute (log scale)
    ax = axes[1, 1]
    style_axes(ax, grid="y", left_spine=True)
    w32 = {r["design"]: r for r in t5[1]["designs"]}
    r16 = t5[0]["recompute_itl"]
    r32 = t5[1]["recompute_itl"]
    cats = ["16.6K\nP99", "16.6K\nMax", "32.8K\nP99", "32.8K\nMax"]
    weir_itl = [w16["weirkv"]["target_itl_p99_ms"], w16["weirkv"]["target_itl_p99_ms"],
                w32["weirkv"]["target_itl_p99_ms"], w32["weirkv"]["target_itl_p99_ms"]]
    rec_itl = [r16["bystander_itl_p99_ms"], r16["bystander_itl_max_ms"],
               r32["bystander_itl_p99_ms"], r32["bystander_itl_max_ms"]]
    ax.set_xlim(-0.55, 3.55)
    ax.set_yscale("log")
    ax.set_ylim(10, 2400)
    bw = 0.34
    for i in range(4):
        ax.bar(i - bw / 2 - 0.015, weir_itl[i], bw, color=BLUE, edgecolor="none", zorder=3, label="WeirKV (host copy, own stream)" if i == 0 else None)
        ax.bar(i + bw / 2 + 0.015, rec_itl[i], bw, color=VERMILION, edgecolor="none", zorder=3, label="Recompute (chunked prefill)" if i == 0 else None)
        ax.text(i - bw / 2 - 0.015, weir_itl[i] * 1.14, f"{weir_itl[i]:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=BLUE)
        ax.text(i + bw / 2 + 0.015, rec_itl[i] * 1.12, f"{rec_itl[i]:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=VERMILION)
    ax.text(3.45, 1650, "15–19× lower tail ITL", ha="right", va="top", fontsize=8.3, fontweight="bold", color=BLUE)
    ax.text(3.45, 1080, "ΔP99 < 1.5 ms vs. no recovery", ha="right", va="top", fontsize=7.6, color=INK_SUB)
    ax.set_xticks(range(4))
    ax.set_xticklabels(cats)
    ax.set_ylabel("Co-running decode ITL (ms, log)")
    ax.legend(loc="upper left", fontsize=7.7)
    title_with_sub(ax, "(d) Co-Running Inter-Token Latency (ITL)", "Dedicated copy stream avoids chunked-prefill decode stalls")

    _save(fig, out, "fig8_vllm_eval", also_png=readme_png)


# =============================================================================
# 4. Remaining Paper Empirical Figures (Figs. 3/6, Fig. 7, Figs. 10-11)
# =============================================================================

def plot_motivation_and_arrival(art: Path, out: Path) -> None:
    p01 = _read_csv(art / "stream/arrival_phase_effect.csv")
    p02 = {(int(r["arrival_offset_s"]), r["design"]): r for r in _read_csv(art / "stream/arrival_entry_decode.csv")}
    recon = [r for r in _read_csv(art / "stream/continuous_reconstruction.csv") if int(r["arrival_offset_s"]) == 20 and r["continuous_pred_s"]]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.55), facecolor=BG)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.16, wspace=0.28)

    ax = axes[0]
    style_axes(ax, grid="y")
    bw = 0.34
    for i, r in enumerate(p01):
        v1, v2 = float(r["lock_first_s"]), float(r["copy_first_s"])
        ax.bar(i - bw / 2 - 0.015, v1, bw, color=STONE_2, label="Lock-first" if i == 0 else None, zorder=3)
        ax.bar(i + bw / 2 + 0.015, v2, bw, color=VERMILION, label="Copy-first" if i == 0 else None, zorder=3)
        ax.text(i - bw / 2 - 0.015, v1 + 1.0, f"{v1:.1f}", ha="center", va="bottom", fontsize=7.8, color=INK_SUB)
        ax.text(i + bw / 2 + 0.015, v2 + 1.0, f"{v2:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=VERMILION)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{r['arrival_offset_s']} s" for r in p01])
    ax.set_ylim(0, 64)
    ax.set_xlabel("Target arrival offset")
    ax.set_ylabel("Mean target latency (s)")
    ax.legend(loc="upper right")
    title_with_sub(ax, "(a) Arrival-Time Reversal", "Copy-first helps at 0 s but slows 5 s & 20 s")

    ax = axes[1]
    style_axes(ax, grid="y")
    for i, d in enumerate([0, 5, 20]):
        for j, (des, col_dec, lab) in enumerate([("lock_first", STONE_2, "Lock-first decode"), ("copy_first", VERMILION, "Copy-first decode")]):
            xi = i + (j - 0.5) * (bw + 0.03)
            w_s = float(p02[(d, des)]["lock_wait_s"])
            dec_s = float(p02[(d, des)]["decode_s"])
            if w_s > 0.2:
                ax.bar(xi, w_s, bw, color=INK, zorder=3, label="Lock wait" if (i == 0 and j == 0) else None)
            ax.bar(xi, dec_s, bw, bottom=w_s, color=col_dec, zorder=3, label=lab if i == 0 else None)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["0 s", "5 s", "20 s"])
    ax.set_ylim(0, 48)
    ax.set_xlabel("Target arrival offset")
    ax.set_ylabel("First-attempt time (s)")
    ax.legend(loc="upper right", fontsize=7.8)
    title_with_sub(ax, "(b) Lock Wait vs. Active Decode", "Execution concurrency dominates total time")

    ax = axes[2]
    style_axes(ax, grid="both", left_spine=True)
    obs = np.array([float(r["observed_decode_s"]) for r in recon])
    pred_c = np.array([float(r["continuous_pred_s"]) for r in recon])
    pred_m = np.array([float(r["mean_concurrency_pred_s"]) for r in recon])
    lo, hi = min(obs.min(), pred_c.min()) - 1.5, max(obs.max(), pred_m.max()) + 1.5
    ax.plot([lo, hi], [lo, hi], color=STONE_3, linestyle="--", linewidth=0.9, label="Exact ($y=x$)")
    mae_c = float(np.mean(np.abs(pred_c - obs)))
    mae_m = float(np.mean(np.abs(pred_m - obs)))
    ax.scatter(obs, pred_m, s=20, alpha=0.6, color=VERMILION, marker="x", label=f"Mean-$\\bar{{b}}$ (MAE {mae_m:.2f} s)")
    ax.scatter(obs, pred_c, s=22, alpha=0.88, color=BLUE, marker="o", edgecolor=BG, linewidth=0.4, label=f"Eq. (5) integral (MAE {mae_c:.2f} s)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Measured late-arrival decode (s)")
    ax.set_ylabel("Predicted decode (s)")
    ax.legend(loc="upper left", fontsize=7.8)
    title_with_sub(ax, "(c) Unseen 20 s Reconstruction", "Eq. (5) tracks departures within 0.47 s MAE")

    _save(fig, out, "fig_motivation_and_arrival")


def plot_stream_control(art: Path, out: Path) -> None:
    theta = _read_csv(art / "stream/theta_stream.csv")
    pred = _read_csv(art / "stream/throughput_pred_vs_meas.csv")
    t3 = {d["design"]: d for d in _read_json(art / "stream/table3_stream_control.json")["designs"]}

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.8), facecolor=BG)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.91, bottom=0.08, wspace=0.25, hspace=0.40)

    ax = axes[0, 0]
    style_axes(ax, grid="both", left_spine=True)
    bs = np.array([int(r["b"]) for r in theta])
    ths = np.array([float(r["theta_ms"]) for r in theta])
    th8 = float(ths[bs == 8][0])
    b_line = np.linspace(1, 8, 80)
    ax.plot(b_line, (b_line / 8.0) * th8, linestyle="--", color=STONE_3, linewidth=1.0, label="Case 1 bound ($k\\,\\theta(8)/8$)")
    ax.plot(bs, ths, color=BLUE, marker="o", linewidth=1.9, markersize=5.5, markeredgecolor=BG, markeredgewidth=0.7, label="Measured $\\theta(b)$")
    k3_y = float(ths[bs == 3][0])
    ax.scatter([3], [k3_y], s=85, color=BLUE, edgecolor=BG, linewidth=1.0, zorder=6)
    ax.annotate("WeirKV picks k = 3\n(smallest Case 1)", xy=(3.0, k3_y + 7), xytext=(1.35, 215),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.0), fontsize=8.0, fontweight="bold", color=BLUE)
    ax.set_xticks(bs)
    ax.set_xlabel("Active decoding concurrency $b$")
    ax.set_ylabel("Step time $\\theta(b)$ (ms/token)")
    ax.legend(loc="upper left")
    title_with_sub(ax, "(a) Offline Step Time $\\theta(b)$", "Superlinear growth places $k \\in \\{3, 4, 6\\}$ in Case 1")

    ax = axes[0, 1]
    style_axes(ax, grid="y", zero_line=True)
    bw = 0.32
    for i, r in enumerate(pred):
        pv, mv = float(r["predicted_throughput_delta_pct"]), float(r["measured_throughput_delta_pct"])
        lo, hi = float(r["ci95_low_pct"]), float(r["ci95_high_pct"])
        ax.bar(i - bw / 2 - 0.015, pv, bw, color=STONE_1, edgecolor=AXIS, linewidth=0.5, label="Proposition 1 pred." if i == 0 else None, zorder=3)
        ax.bar(i + bw / 2 + 0.015, mv, bw, color=BLUE, edgecolor="none", label="Measured (95% CI)" if i == 0 else None, zorder=3)
        ax.errorbar(i + bw / 2 + 0.015, mv, yerr=[[mv - lo], [hi - mv]], fmt="none", ecolor=INK, elinewidth=1.0, capsize=3.0, zorder=5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"k = {r['k']}" for r in pred])
    ax.set_ylim(-9.5, 18.5)
    ax.set_ylabel("Throughput change vs. no limit (%)")
    ax.legend(loc="lower right")
    title_with_sub(ax, "(b) Throughput: Predicted vs. Measured", "Every prediction falls inside the measured 95% CI")

    ax = axes[1, 0]
    style_axes(ax, grid="y", zero_line=True)
    chosen = [("limit_k2", "k = 2"), ("weirkv_k3", "WeirKV (k = 3)"), ("limit_k4", "k = 4")]
    for i, (key, lab) in enumerate(chosen):
        a_v, t_v = t3[key]["delta_all_vs_no_limit_pct"], t3[key]["delta_target_vs_no_limit_pct"]
        ax.bar(i - bw / 2 - 0.015, a_v, bw, color=BLUE if key == "weirkv_k3" else STONE_2, label="All-request mean" if i == 1 else None, zorder=3)
        ax.bar(i + bw / 2 + 0.015, t_v, bw, color=BLUE_LIGHT if key == "weirkv_k3" else STONE_1, edgecolor=BLUE if key == "weirkv_k3" else "none", linewidth=0.7, label="Target mean" if i == 1 else None, zorder=3)
        ax.text(i - bw / 2 - 0.015, a_v - 1.2, f"{a_v:.1f}%", ha="center", va="top", fontsize=8.0,
                fontweight="bold" if key == "weirkv_k3" else "normal", color=BLUE if key == "weirkv_k3" else INK_SUB)
    ax.set_xticks(range(3))
    ax.set_xticklabels([c[1] for c in chosen])
    ax.set_ylim(-40, 5)
    ax.set_ylabel("Latency change vs. no limit (%)")
    ax.legend(loc="lower right")
    title_with_sub(ax, "(c) Latency Reduction vs. No Limit", "Rule-selected k = 3 achieves lowest latency")

    ax = axes[1, 1]
    style_axes(ax, grid="y")
    mem_items = [
        ("Lock-first\n(1 buf)", t3["lock_first"]["peak_copy_gib_per_gpu"], STONE_1, INK_SUB),
        ("Copy-first\n(8 bufs)", t3["copy_first"]["peak_copy_gib_per_gpu"], VERMILION, VERMILION),
        ("No-lock\n(7 bufs)", t3["no_lock"]["peak_copy_gib_per_gpu"], OCHRE, OCHRE),
        ("WeirKV\n(m = 2)", t3["weirkv_k3"]["peak_copy_gib_per_gpu"], BLUE, BLUE),
    ]
    for i, (lab, v, col, tc) in enumerate(mem_items):
        ax.bar(i, v, 0.54, color=col, zorder=3)
        ax.text(i, v + 0.16, f"{v:.2f} GiB", ha="center", va="bottom", fontsize=8.2, fontweight="bold" if i == 3 else "normal", color=tc)
    ax.set_xticks(range(4))
    ax.set_xticklabels([m[0] for m in mem_items])
    ax.set_ylim(0, 8.2)
    ax.set_ylabel("Peak copy memory / GPU (GiB)")
    title_with_sub(ax, "(d) Bounded Copy Memory (m = 2)", "4.0× smaller copy buffer than copy-first")

    _save(fig, out, "fig7_stream_control")


def plot_cross_platform_and_service(art: Path, out: Path) -> None:
    xp = _read_json(art / "stream/cross_platform_summary.json")["platforms"]
    svc = {(r["load"].split()[0], r["design"]): r for r in _read_json(art / "service/service_six_blocks.json")["summary"]}

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.65), facecolor=BG)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.80, bottom=0.16, wspace=0.30)

    ax = axes[0]
    style_axes(ax, grid="y", zero_line=True)
    bw = 0.34
    labels = ["4090\n8B (mix)", "H800\n8B (mix)", "H800\n8B (chk)", "A100\n14B (mix)"]
    for i, p in enumerate(xp):
        ax.bar(i - bw / 2 - 0.015, p["lock_first_s"], bw, color=STONE_2, label="Lock-first" if i == 0 else None, zorder=3)
        ax.bar(i + bw / 2 + 0.015, p["copy_first_s"], bw, color=VERMILION, label="Copy-first" if i == 0 else None, zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(-14, 48)
    ax.set_ylabel("Check-trig. minus Immed. (s)")
    ax.legend(loc="upper left")
    title_with_sub(ax, "(a) Across GPUs & Models", "Contention shifts hold on H800 & A100")

    ax = axes[1]
    style_axes(ax, grid="y")
    xs = [0.0, 0.85, 2.0, 2.85, 3.70]
    items = [
        ("Low\nWeirKV", svc[("Low", "weirkv_k3")], BLUE, BLUE),
        ("Low\nCopy-1st", svc[("Low", "copy_first_4")], STONE_1, INK_SUB),
        ("High\nWeirKV", svc[("High", "weirkv_k3")], BLUE, BLUE),
        ("High\nCopy-1st", svc[("High", "copy_first_4")], STONE_2, INK_SUB),
        ("High\nNo-lock", svc[("High", "no_lock_8")], VERMILION, VERMILION),
    ]
    for xi, (lab, r, col, tc) in zip(xs, items):
        ax.bar(xi, r["mean_response_s"], 0.60, color=col, zorder=3)
        ax.errorbar(xi, r["mean_response_s"], yerr=r["response_se_s"], fmt="none", ecolor=tc, elinewidth=1.0, capsize=2.8, zorder=5)
        ax.text(xi, r["mean_response_s"] + r["response_se_s"] + 2.5, f"{r['mean_response_s']:.1f}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold" if col == BLUE else "normal", color=tc)
    ax.set_xticks(xs)
    ax.set_xticklabels([x[0] for x in items], fontsize=7.9)
    ax.set_ylim(0, 160)
    ax.set_ylabel("Mean session response (s)")
    title_with_sub(ax, "(b) 4-Turn Open-Arrival Service", "WeirKV (k = 3) leads at low & high load")

    ax = axes[2]
    style_axes(ax, grid="y")
    hi_items = [
        ("WeirKV\n(k = 3)", svc[("High", "weirkv_k3")], BLUE),
        ("Copy-first\n(4 slots)", svc[("High", "copy_first_4")], STONE_2),
        ("No-lock\n(8 slots)", svc[("High", "no_lock_8")], STONE_1),
    ]
    for i, (lab, r, col) in enumerate(hi_items):
        ax.bar(i, r["goodput_per_s"], 0.48, color=col, zorder=3)
        ax.errorbar(i, r["goodput_per_s"], yerr=r["goodput_se_per_s"], fmt="none", ecolor=INK, elinewidth=1.0, capsize=2.8, zorder=5)
    ax.set_xticks(range(3))
    ax.set_xticklabels([h[0] for h in hi_items], fontsize=8.2)
    ax.set_ylim(0, 0.112)
    ax.set_ylabel("High-load goodput (req/s)", color=BLUE)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_color(AXIS)
    mems = [h[1]["peak_gib_per_gpu"] for h in hi_items]
    ax2.plot(range(3), mems, color=VERMILION, marker="D", linewidth=1.6, markersize=5.2, markeredgecolor=BG, markeredgewidth=0.6)
    for i, mv in enumerate(mems):
        ax2.text(i, mv + 0.55, f"{mv:.1f} GiB", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=VERMILION)
    ax2.set_ylim(8.5, 19.5)
    ax2.set_ylabel("Peak GPU memory / GPU (GiB)", color=VERMILION)
    title_with_sub(ax, "(c) Goodput & Peak Memory", "+22.2% goodput with 31% less peak memory")

    _save(fig, out, "fig10_11_cross_and_service")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--artifacts", default=None, help="Path to artifacts/ directory.")
    ap.add_argument("--out", default=None, help="Output directory for PDF/PNG figures.")
    args = ap.parse_args(argv)

    root = _repo_root()
    art = Path(args.artifacts) if args.artifacts else (root / "artifacts")
    out = Path(args.out) if args.out else (root / "figures/out")

    apply_style()
    plot_motivation_and_arrival(art, out)
    plot_stream_control(art, out)
    plot_vllm_eval(art, out)
    plot_cross_platform_and_service(art, out)

    generated = sorted(out.glob("*.pdf"))
    print(f"Generated {len(generated)} vector PDF figures (+ PNGs) in {out}:")
    for p in generated:
        print(f"  - {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
