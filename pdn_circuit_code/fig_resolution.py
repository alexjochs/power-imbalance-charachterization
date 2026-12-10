#!/usr/bin/env python3
"""Figure: what the 20 Hz meter averages away, against the kernel model.

Usage (from pdn_circuit_code/):  ../.venv/bin/python fig_resolution.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vstack import transient as tx  # noqa: E402
from vstack.traces import PowerTrace  # noqa: E402
from fig_style import (COL, GREY_DARK, GREY_MID, INK, RES, ROOT, SMALL_PT,
                       despine, save, stroke, use_style)  # noqa: E402

FIT = RES / "burst_cal" / "fit_kernel_weights_capped.json"
RUN, TAG = ROOT / "artifacts" / "dsv4pro_tp8", "q90"
GPU = 0
BIN_MS = 0.1
SPAN_S = 1.0
ZOOM_MS = 20.0
METER_AVG_MS = 25.0
NCOL = 640
BAND = "0.78"
LOADED_W = 150.0


def load():
    """(t_model, p_model, t_meter, p_meter) for one GPU, on one wall clock."""
    prices, idle, _ = tx.load_prices(FIT)
    rec = tx.reconstruct(str(RUN), TAG, prices, idle, BIN_MS,
                         cache_dir=str(ROOT / "artifacts" / "cache"))
    tm, pm = rec["t_wall"], rec["power"][:, GPU]
    trace = PowerTrace.load(str(RUN))
    keep = (trace.t >= tm[0]) & (trace.t <= tm[-1])
    return tm, pm, trace.t[keep], trace.power[keep, GPU]


def meter_equivalent(pm):
    """The model put through the meter's integration: a 25 ms running mean."""
    k = int(round(METER_AVG_MS / BIN_MS))
    return np.convolve(pm, np.ones(k) / k, mode="same")


def pick_window(pm, sm):
    """The second to draw and the stretch of it to magnify, by a fixed rule."""
    n = int(round(SPAN_S / (BIN_MS / 1e3)))
    starts = np.arange(0, len(sm) - n, 2000)
    score = np.array([np.ptp(sm[i:i + n]) if sm[i:i + n].min() > LOADED_W
                      else -1.0 for i in starts])
    i0 = int(starts[int(np.argmax(score))])
    z0 = i0 + 3 * n // 4
    return i0, i0 + n, z0, z0 + int(round(ZOOM_MS / BIN_MS))


def band(t, p, ncol=NCOL):
    """Per-column (min, max) of the model, so the band is what the page shows."""
    edges = np.linspace(t[0], t[-1], ncol + 1)
    idx = np.clip(np.searchsorted(edges, t, "right") - 1, 0, ncol - 1)
    lo = np.full(ncol, np.inf)
    hi = np.full(ncol, -np.inf)
    np.minimum.at(lo, idx, p)
    np.maximum.at(hi, idx, p)
    ok = np.isfinite(lo)
    return 0.5 * (edges[:-1] + edges[1:])[ok], lo[ok], hi[ok]


def panel_second(ax, tm, pm, sm, tn, pn, i0, i1, z0, ylim) -> None:
    t0 = tm[i0]
    y = pm[i0:i1]
    tc, lo, hi = band(tm[i0:i1], y)
    ax.fill_between((tc - t0) * 1e3, lo, hi, facecolor=BAND, edgecolor="none",
                    zorder=1, label="model, 0.1 ms range")
    ax.plot((tm[i0:i1] - t0) * 1e3, sm[i0:i1], lw=stroke(0.7), color=GREY_DARK,
            ls=(0, (2.6, 1.4)), zorder=3,
            label=f"model, {METER_AVG_MS:g} ms mean")

    m = (tn >= tm[i0]) & (tn <= tm[i1 - 1])
    x = (tn[m] - t0) * 1e3
    ax.step(x, pn[m], where="post", lw=stroke(0.9), color=INK, zorder=4,
            marker="o", ms=2.6, markevery=[], label="meter, 20 Hz")
    ax.plot(x, pn[m], ls="none", marker="o", ms=2.6, color=INK,
            markeredgecolor="white", markeredgewidth=stroke(0.3), zorder=5)

    zx = (tm[z0] - t0) * 1e3
    ax.add_patch(Rectangle((zx, ylim[0]), ZOOM_MS, ylim[1] - ylim[0],
                           facecolor="none", edgecolor=INK, lw=stroke(0.5),
                           zorder=6))

    ax.set_xlim(0, SPAN_S * 1e3)
    ax.set_ylim(*ylim)
    ax.set_xticks([])
    ax.set_ylabel("power (W)")
    despine(ax, keep=("left",))
    return zx


def panel_slice(ax, tm, pm, tn, pn, z0, z1, ylim) -> None:
    t0 = tm[z0]
    x = (tm[z0:z1] - t0) * 1e3
    y = pm[z0:z1]
    ax.plot(x, y, lw=stroke(0.5), color=GREY_DARK, zorder=2)

    j = int(np.argmin(np.abs(tn - tm[(z0 + z1) // 2])))
    ax.plot([0, ZOOM_MS], [pn[j], pn[j]], lw=stroke(0.9), color=INK, zorder=3)

    ax.set_xlim(0, ZOOM_MS)
    ax.set_ylim(*ylim)
    ticks = np.arange(0, ZOOM_MS + 1, 5)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks[:-1]] + [f"{ticks[-1]:g} ms"])
    ax.set_ylabel("power (W)")
    txt = ax.text(0.5, 1.03,
                  f"{ZOOM_MS:g} ms, {int(SPAN_S * 1e3 / ZOOM_MS)}$\\times$",
                  transform=ax.transAxes, fontsize=SMALL_PT, ha="center",
                  va="bottom")
    despine(ax)
    return txt


def fan_x(ax_a, ax_b, zx, ylim, y_disp):
    """Where the two fan lines sit, in display x, at one display height."""
    xs = []
    for dx, xb in ((0.0, 0.0), (ZOOM_MS, ZOOM_MS)):
        ax0, ay0 = ax_a.transData.transform((zx + dx, ylim[0]))
        bx0, by0 = ax_b.transData.transform((xb, ylim[1]))
        t = (y_disp - ay0) / (by0 - ay0)
        xs.append(ax0 + t * (bx0 - ax0))
    return xs


def clear_the_fan(fig, ax_a, ax_b, txt, zx, ylim) -> None:
    """Centre the magnification label in the channel the fan leaves open."""
    fig.canvas.draw()
    box = txt.get_window_extent(fig.canvas.get_renderer())
    left, right = sorted(fan_x(ax_a, ax_b, zx, ylim, box.y1))
    gap = right - left
    if gap < box.width + 8.0:
        print(f"  warning: fan channel {gap:.0f} px, label {box.width:.0f} px")
    txt.set_x(ax_b.transAxes.inverted().transform(
        (0.5 * (left + right), 0.0))[0])


def fan(fig, ax_a, ax_b, zx, ylim) -> None:
    """Two lines from the marked slice above to the lower panel's top corners."""
    for dx, xb in ((0.0, 0.0), (ZOOM_MS, ZOOM_MS)):
        fig.add_artist(ConnectionPatch(
            xyA=(zx + dx, ylim[0]), coordsA=ax_a.transData,
            xyB=(xb, ylim[1]), coordsB=ax_b.transData,
            lw=stroke(0.4), color=GREY_MID, zorder=0))


def main() -> None:
    use_style()
    tm, pm, tn, pn = load()
    sm = meter_equivalent(pm)
    i0, i1, z0, z1 = pick_window(pm, sm)
    y, m = pm[i0:i1], (tn >= tm[i0]) & (tn <= tm[i1 - 1])
    print(f"second at t+{(tm[i0] - tm[0]):.2f} s: model {y.min():.0f}-{y.max():.0f} W, "
          f"{METER_AVG_MS:g} ms mean {sm[i0:i1].min():.0f}-{sm[i0:i1].max():.0f} W, "
          f"meter {pn[m].min():.0f}-{pn[m].max():.0f} W over {int(m.sum())} samples")
    print(f"  time below 200 W {np.mean(y < 200) * 100:.0f}%, above 500 W "
          f"{np.mean(y > 500) * 100:.0f}%, inside the meter's range "
          f"{np.mean((y >= pn[m].min()) & (y <= pn[m].max())) * 100:.0f}%")
    mid = 0.5 * (y.min() + y.max())
    print(f"  means: model {y.mean():.1f} W, meter {pn[m].mean():.1f} W; "
          f"{int(np.sum((y[:-1] < mid) & (y[1:] >= mid)))} upward crossings of "
          f"the midpoint in the second; slice swing {np.ptp(pm[z0:z1]):.0f} W")

    _, lo, hi = band(tm[i0:i1], y)
    ylim = (lo.min() - 4, hi.max() + 4)
    fig, axes = plt.subplots(2, 1, figsize=(COL, 2.48), height_ratios=[0.92, 0.85],
                             layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.04)
    zx = panel_second(axes[0], tm, pm, sm, tn, pn, i0, i1, z0, ylim)
    txt = panel_slice(axes[1], tm, pm, tn, pn, z0, z1, ylim)
    axes[0].legend(loc="lower left", bbox_to_anchor=(-0.01, 1.03), ncol=3,
                   handlelength=1.5, columnspacing=0.9, borderaxespad=0.0,
                   handletextpad=0.35)
    fan(fig, axes[0], axes[1], zx, ylim)
    clear_the_fan(fig, axes[0], axes[1], txt, zx, ylim)
    save(fig, "fig_resolution")


if __name__ == "__main__":
    main()
