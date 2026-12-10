#!/usr/bin/env python3
"""Figure 3: the collective sets the dynamic differential.

Usage (from pdn_circuit_code/):  ../.venv/bin/python fig_skew.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arrival_skew import align_collectives  # noqa: E402
from fig_style import (BASE_PT, BOLD, COL, GREY_DARK, GREY_LIGHT, GREY_MID, INK,
                       RES, ROOT, SMALL_PT, despine, save, stroke,
                       use_style)  # noqa: E402

SKEW = RES / "ring_skew"
PREFILL_RUN = ROOT / "artifacts" / "dsv4pro_heavy2"
PREFILL_TAG = "prefill"
ALLREDUCE = "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"

REGIMES = [
    ("serving", "batched ShareGPT serving", "o", INK),
    ("decode", "decode", "^", INK),
    ("prefill", "single-stream prefill", "s", INK),
]


def regime(label: str) -> str:
    if "prefill" in label:
        return "prefill"
    if "decode" in label:
        return "decode"
    return "serving"


def load_scaling() -> dict[str, list[tuple[float, float]]]:
    """(all-reduce duration, arrival spread) in microseconds, by regime."""
    pts: dict[str, list[tuple[float, float]]] = {k: [] for k, *_ in REGIMES}
    for w in json.load(open(SKEW / "production_windows.json")):
        pts[regime(w["label"])].append((w["AR_dur_us_p50"], w["spread_us_p50"]))
    return pts


def load_timeline():
    """Two adjacent all-reduces in heavy prefill, with per-rank busy time."""
    path = next(PREFILL_RUN.glob(f"kernels_*_{PREFILL_TAG}.csv.gz"))
    df = pd.read_csv(path, usecols=["start_ns", "dur_ns", "device", "name"],
                     dtype={"start_ns": np.int64, "dur_ns": np.int64,
                            "device": np.int16, "name": "category"})
    is_nccl = df.name.astype(str).str.startswith("nccl").to_numpy()
    ar = df[df.name.astype(str).eq(ALLREDUCE)].sort_values("start_ns")
    devs = list(range(8))
    S, D, _ = align_collectives(
        {d: ar[ar.device == d].start_ns.to_numpy() for d in devs},
        {d: ar[ar.device == d].dur_ns.to_numpy() for d in devs}, devs)

    first = S.min(0)
    spread = S.max(0) - first
    period = np.diff(first)
    dur = D.max(0)
    p_ref = np.median(period[period > np.median(period)])
    n = S.shape[1]
    cand = np.arange(int(0.35 * n), int(0.65 * n))
    cand = cand[np.abs(period[cand] - p_ref) < 0.04 * p_ref]
    score = (np.abs(spread[cand] - np.median(spread))
             + np.abs(spread[cand + 1] - np.median(spread))
             + np.abs(dur[cand] - np.median(dur))) / np.median(spread)
    i = int(cand[np.argmin(score)])

    starts, ends = S[:, i:i + 2], S[:, i:i + 2] + D[:, i:i + 2]
    t0 = starts[:, 0].min() - 1_200_000            # 1.2 ms of lead-in
    t1 = ends[:, 1].max() + 600_000
    mc = pd.read_csv(next(PREFILL_RUN.glob(f"memcpy_*_{PREFILL_TAG}.csv.gz")),
                     usecols=["start_ns", "dur_ns", "device"],
                     dtype={"start_ns": np.int64, "dur_ns": np.int64,
                            "device": np.int16})
    busy = []
    for d in devs:
        m = (df.device.to_numpy() == d) & ~is_nccl
        c = mc.device.to_numpy() == d
        s = np.concatenate([df.start_ns.to_numpy()[m], mc.start_ns.to_numpy()[c]])
        e = np.concatenate([df.start_ns.to_numpy()[m] + df.dur_ns.to_numpy()[m],
                            mc.start_ns.to_numpy()[c] + mc.dur_ns.to_numpy()[c]])
        k = (e > t0) & (s < t1)
        busy.append(merge(np.clip(s[k], t0, t1), np.clip(e[k], t0, t1)))
    return t0, starts - t0, ends - t0, [b - t0 for b in busy]


def merge(s: np.ndarray, e: np.ndarray, tol_ns: int = 20_000) -> np.ndarray:
    """Union of intervals, joining gaps below the drawing's own resolution."""
    if len(s) == 0:
        return np.zeros((0, 2), np.int64)
    o = np.argsort(s)
    s, e = s[o], e[o]
    out = [[s[0], e[0]]]
    for a, b in zip(s[1:], e[1:]):
        if a - out[-1][1] <= tol_ns:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return np.array(out, np.int64)


def panel_scaling(ax) -> None:
    pts = load_scaling()
    for key, label, marker, face in REGIMES:
        p = np.array(pts[key])
        ax.scatter(p[:, 0], p[:, 1], marker=marker, s=19, facecolor=face,
                   edgecolor=INK, lw=stroke(0.7), zorder=4, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(28, 11000)
    ax.set_ylim(6.0, 1800)
    ax.set_xlabel(r"all-reduce duration ($\mu$s)")
    ax.set_ylabel(r"arrival spread ($\mu$s)")
    ax.set_title("(a) every captured production window", loc="left",
                 fontsize=BASE_PT, pad=3.0)
    # upper left: the corner a proportional relation always leaves empty
    ax.legend(loc="upper left", fontsize=SMALL_PT, handletextpad=0.3,
              borderaxespad=0.2)
    despine(ax)


def panel_timeline(ax) -> None:
    _, starts, ends, busy = load_timeline()
    ms = 1e-6
    spread_us = (starts[:, 1].max() - starts[:, 1].min()) / 1e3
    t_end = starts[:, 1].max() * ms + 0.70
    h = 0.56
    order = np.argsort(starts[:, 0])
    for row, g in enumerate(order):
        y = 7 - row
        for a, b in busy[g]:
            ax.add_patch(plt.Rectangle((a * ms, y - h / 2), (b - a) * ms, h,
                                       facecolor=INK, edgecolor="none",
                                       zorder=3))
        for j in range(2):
            s, e = starts[g, j] * ms, ends[g, j] * ms
            last_in = starts[:, j].max() * ms
            # open wedge: in the collective, still waiting for the last rank
            ax.add_patch(plt.Rectangle((s, y - h / 2), max(last_in - s, 0), h,
                                       facecolor="white", edgecolor=GREY_DARK,
                                       lw=stroke(0.4), zorder=3))
            ax.add_patch(plt.Rectangle((max(s, last_in), y - h / 2),
                                       e - max(s, last_in), h,
                                       facecolor=GREY_LIGHT, edgecolor=GREY_DARK,
                                       lw=stroke(0.4), zorder=3))
    for j in range(2):
        ax.axvline(starts[:, j].min() * ms, color=GREY_MID, lw=stroke(0.5),
                   ls=(0, (1.0, 1.6)), zorder=2)
        ax.axvline(starts[:, j].max() * ms, color=GREY_DARK, lw=stroke(0.6),
                   ls=(0, (1.4, 1.4)), zorder=2)

    # the skew window at the second collective, called out
    lo, hi = starts[:, 1].min() * ms, starts[:, 1].max() * ms
    ax.annotate("", xy=(lo, 8.15), xytext=(hi, 8.15),
                arrowprops=dict(arrowstyle="<->", lw=stroke(0.6), color=INK,
                                mutation_scale=5 * BOLD))
    ax.text(lo - 0.30, 8.15, f"{spread_us:.0f} " + r"$\mu$s first-to-last"
            "\narrival spread", ha="right", va="center", fontsize=SMALL_PT,
            linespacing=1.15)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=INK, edgecolor="none"),
               plt.Rectangle((0, 0), 1, 1, facecolor="white",
                             edgecolor=GREY_DARK, lw=stroke(0.5)),
               plt.Rectangle((0, 0), 1, 1, facecolor=GREY_LIGHT,
                             edgecolor=GREY_DARK, lw=stroke(0.5))]
    ax.legend(handles, ["compute and copy", "in collective, waiting",
                        "all ranks in"],
              loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3,
              fontsize=SMALL_PT, handlelength=1.1, handleheight=0.85,
              columnspacing=0.9, handletextpad=0.35)
    ax.set_ylim(-0.75, 9.0)
    ax.set_yticks(range(8))
    ax.set_yticklabels([str(g) for g in order[::-1]])
    ax.set_ylabel("GPU, in arrival order")
    ax.set_xlim(0, t_end)
    ax.set_xlabel("time (ms)")
    ax.set_title("(b) two collectives in heavy prefill", loc="left",
                 fontsize=BASE_PT, pad=3.0)
    despine(ax)
    ax.tick_params(axis="y", length=0, pad=2.0)


def main() -> None:
    use_style()
    fig, (ax, bx) = plt.subplots(
        2, 1, figsize=(COL, 4.10), gridspec_kw={"height_ratios": [0.70, 1.0]},
        layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, hspace=0.03)
    panel_scaling(ax)
    panel_timeline(bx)
    save(fig, "fig3_skew")


if __name__ == "__main__":
    main()
