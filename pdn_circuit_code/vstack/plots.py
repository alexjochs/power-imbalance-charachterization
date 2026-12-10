"""Paper-style figures for power-trace analysis (light mode, matplotlib)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .traces import PowerTrace

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASE = "#c3c2b7"
BLUE = "#2a78d6"
BLUE_150 = "#b7d3f6"
ORANGE = "#eb6834"

DIVERGING = LinearSegmentedColormap.from_list(
    "vstack_div", ["#104281", "#3987e5", "#cde2fb", "#f0efec", "#f5b3b3", "#e34948", "#8f1d1d"]
)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "text.color": INK,
    "axes.edgecolor": BASE, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.labelsize": 10, "axes.titlesize": 11, "legend.frameon": False, "legend.fontsize": 9,
})


def _shade_windows(ax, trace: PowerTrace, t0: float):
    ymax = ax.get_ylim()[1]
    for tag, (a, b) in sorted(trace.windows.items(), key=lambda kv: kv[1][0]):
        ax.axvspan(a - t0, b - t0, color=GRID, alpha=0.45, zorder=0)
        ax.text((a + b) / 2 - t0, ymax, tag, ha="center", va="bottom",
                fontsize=8, color=INK2)


def envelope_figure(trace: PowerTrace, out: str | Path, title: str = "") -> Path:
    """Stack-mean line with min-max envelope across GPUs; windows shaded."""
    t0 = trace.t[0]
    tt = trace.t - t0
    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    ax.fill_between(tt, trace.power.min(axis=1), trace.power.max(axis=1),
                    color=BLUE_150, lw=0, label="min–max across 8 GPUs")
    ax.plot(tt, trace.stack_mean(), color=BLUE, lw=1.2, label="per-GPU mean")
    ax.set_xlabel("time (s)"); ax.set_ylabel("power per GPU (W)")
    if title:
        ax.set_title(title, loc="left")
    ax.legend(loc="upper left", ncols=2)
    _shade_windows(ax, trace, t0)
    fig.savefig(out, dpi=200); plt.close(fig)
    return Path(out)


def spread_figure(trace: PowerTrace, out: str | Path, title: str = "") -> Path:
    """Cross-GPU max-min spread over time (the balancer's burden)."""
    t0 = trace.t[0]
    fig, ax = plt.subplots(figsize=(9, 2.6), layout="constrained")
    ax.plot(trace.t - t0, trace.spread(), color=ORANGE, lw=1.0)
    ax.set_xlabel("time (s)"); ax.set_ylabel("max−min across GPUs (W)")
    if title:
        ax.set_title(title, loc="left")
    ax.set_ylim(bottom=0)
    _shade_windows(ax, trace, t0)
    fig.savefig(out, dpi=200); plt.close(fig)
    return Path(out)


def deviation_heatmap(trace: PowerTrace, out: str | Path, title: str = "") -> Path:
    """GPU x time heatmap of signed deviation from the stack mean (diverging)."""
    dev = trace.deviation().T  # (N, T)
    lim = max(1.0, np.percentile(np.abs(dev), 99.5))
    t0 = trace.t[0]
    fig, ax = plt.subplots(figsize=(9, 2.8), layout="constrained")
    im = ax.imshow(dev, aspect="auto", cmap=DIVERGING,
                   norm=TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim),
                   extent=[0, trace.t[-1] - t0, len(trace.gpus) - 0.5, -0.5],
                   interpolation="nearest")
    ax.set_yticks(range(len(trace.gpus)), [f"GPU {g}" for g in trace.gpus], fontsize=8)
    ax.set_xlabel("time (s)"); ax.grid(False)
    if title:
        ax.set_title(title, loc="left")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("deviation from stack mean (W)", fontsize=9, color=INK2)
    cb.outline.set_visible(False)
    fig.savefig(out, dpi=200); plt.close(fig)
    return Path(out)
