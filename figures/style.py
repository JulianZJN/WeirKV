"""Clean editorial publication visual style for WeirKV (Tufte / Nature / OSDI grammar).

Design principles:
  - Pure white (#FFFFFF) canvas with zero rounded dashboard cards, gradients, or pill boxes
  - Genuine Regular + Bold + Italic sans-serif typography (Arial / DejaVu Sans)
  - High data-ink ratio: top & right spines removed, hairline 0.6pt horizontal grids,
    crisp sharp-edged geometric bars, direct typographic annotations
  - Restrained 3-ink editorial palette:
      * Deep Prussian Blue (#1B3B6F) for WeirKV
      * Muted Brick Vermilion (#C2412D) for contention penalties / recompute spikes
      * Warm Stone Grays (#DDDCD7, #A8A29E, #57534E) for baselines & structural hairlines
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Pure paper & ink
BG = "#FFFFFF"
INK = "#111111"           # Deep true ink black
INK_SUB = "#525252"       # Secondary neutral charcoal
INK_MUTE = "#78716C"      # Warm stone muted annotations
RULE = "#E5E5E5"          # Crisp 0.6pt hairline grid / divider
AXIS = "#262626"          # Sharp baseline axis

# Restrained editorial color inks (zero neon, zero AI cyan-pink)
BLUE = "#1B3B6F"          # Primary WeirKV accent (Prussian Blue)
BLUE_LIGHT = "#D9E2EC"    # Soft tint for secondary WeirKV series / bands
VERMILION = "#C2412D"     # Contention / penalty / recompute
OCHRE = "#C48A2A"         # Auxiliary series (e.g., k=4 / TP=4)
SAGE = "#3D7068"          # Auxiliary series when a 4th distinct hue is needed

# Warm stone neutral baselines
STONE_1 = "#E2E0DB"       # Light baseline bar
STONE_2 = "#B8B5AD"       # Medium baseline bar
STONE_3 = "#78746C"       # Dark baseline bar / line


def apply_style() -> None:
    """Configure matplotlib for crisp, print-ready editorial typography."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.labelsize": 9.0,
            "axes.labelcolor": INK_SUB,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.75,
            "axes.facecolor": BG,
            "xtick.color": INK_SUB,
            "ytick.color": INK_SUB,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "legend.frameon": False,
            "grid.color": RULE,
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "figure.facecolor": BG,
            "savefig.facecolor": BG,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(
    ax: plt.Axes,
    *,
    grid: str = "y",
    left_spine: bool = False,
    zero_line: bool = False,
) -> None:
    """Minimalist editorial axes: hairline grid, sharp baseline, zero visual clutter."""
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left_spine)
    ax.spines["left"].set_color(AXIS)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="x", length=0 if grid == "y" else 3.0, width=0.7, pad=5)
    ax.tick_params(axis="y", length=0 if not left_spine else 3.0, width=0.7, pad=4)
    if grid in ("x", "y", "both"):
        ax.grid(True, axis=grid, color=RULE, linestyle="-", linewidth=0.6)
    else:
        ax.grid(False)
    if zero_line:
        ax.axhline(0.0, color=AXIS, linewidth=0.75, zorder=2)


def title_with_sub(ax: plt.Axes, title: str, subtitle: str = "") -> None:
    """Left-aligned bold title + regular-weight muted subtitle (Nature / NYT style)."""
    if subtitle:
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=18)
        ax.text(
            0.0,
            1.045,
            subtitle,
            transform=ax.transAxes,
            fontsize=8.2,
            fontweight="normal",
            color=INK_SUB,
            ha="left",
            va="bottom",
        )
    else:
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=8)
