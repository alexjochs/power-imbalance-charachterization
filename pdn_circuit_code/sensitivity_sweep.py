#!/usr/bin/env python3
"""Systematic sensitivity sweep over the PDN loss model's assumed parameters.

Usage:
    sensitivity_sweep.py [RUN_DIR] [OUT_DIR] [--windows decode,q90]
                         [--check-run DIR --check-windows q90]
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from vstack import plots
from vstack.pdn import (BASELINES, ConvParams, SegmentR, StackParams,
                        busbar_area_mm2, conventional_losses, stacked_losses)
from vstack.traces import PowerTrace


ETA_FE_SWEEP = (0.85, 1.00)
ETA_FE_HW_BRACKET = (0.958, 0.991)
ETA_FE_ASSERT_98 = 0.98
ETA_FE_DEFAULT = 0.975

ETA_BAL_SWEEP = (0.70, 0.95)
ETA_BAL_PUBLISHED = (0.777, 0.881)
ETA_BAL_IVORY = (0.800, 0.813)
ETA_BAL_DEFAULT = 0.881

R_TOTAL_DEFAULT = SegmentR().total          # 45 uOhm
R_TOTAL_SWEEP = (4.5e-6, 4.5e-4)            # 0.1x .. 10x default, log axis
R_TOTAL_PHILLIPS = (28e-6, 45e-6)           # target-Z range [HW]
R_TOTAL_FLOOR = 9e-6

LINK_RATIO_SWEEP = (0.5, 32.0)
LINK_RATIO_DEFAULT = 4.0

EXCLUDE_FROM_FIGS = ("end_to_end_pessimistic",)
PRIMARY_BASELINE = "two_stage_commercial"

BASELINE_FLAGS = {
    "zhu2024_direct": "[HW]",
    "two_stage_commercial": "[HW, composite]",
    "dpm_lightload_pwm": "[SIM]",
    "end_to_end_pessimistic": "[ASSERT]",
}

plt.rcParams.update({"figure.dpi": 200, "savefig.bbox": "tight"})


def loaded_span(w: PowerTrace) -> tuple[int, int]:
    """Longest run of samples where the stack is actually under load."""
    m = w.stack_mean()
    busy = m > 0.5 * (m.max() + m.min())
    best = cur = None
    for i, b in enumerate(busy):
        if b:
            cur = (cur[0], i) if cur else (i, i)
            if best is None or cur[1] - cur[0] > best[1] - best[0]:
                best = cur
        else:
            cur = None
    return best if best else (0, len(m) - 1)


def trim(w: PowerTrace) -> PowerTrace:
    i0, i1 = loaded_span(w)
    return w.between(w.t[i0], w.t[i1])


def conv_loss(w: PowerTrace, baseline, sp: StackParams, r: SegmentR = None) -> float:
    r = r if r is not None else sp.r
    return conventional_losses(
        w, ConvParams(v_core=sp.v_core, r=r, baseline=baseline))["avg_loss_w"]


def reduction(w: PowerTrace, sp: StackParams, baseline, r: SegmentR = None) -> float:
    """Percent PDN loss reduction of the stack against one conventional baseline."""
    c = conv_loss(w, baseline, sp, r)
    s = stacked_losses(w, sp)["avg_loss_w"]
    return 100.0 * (1.0 - s / c) if c else float("nan")


def zero_crossing(x: np.ndarray, y: np.ndarray) -> float | None:
    """First x at which y crosses zero, by linear interpolation."""
    idx = np.nonzero(np.diff(np.sign(y)))[0]
    if not len(idx):
        return None
    k = idx[0]
    if y[k + 1] == y[k]:
        return float(x[k])
    return float(x[k] + (x[k + 1] - x[k]) * (0.0 - y[k]) / (y[k + 1] - y[k]))


def sweep_eta_fe(w, sp, n=121):
    etas = np.linspace(*ETA_FE_SWEEP, n)
    out = {"x": etas.tolist(), "curves": {}, "breakeven": {}}
    for name, b in BASELINES.items():
        c = conv_loss(w, b, sp)
        y = np.array([100.0 * (1.0 - stacked_losses(
            w, replace(sp, eta_front_end=e))["avg_loss_w"] / c) for e in etas])
        out["curves"][name] = y.tolist()
        out["breakeven"][name] = zero_crossing(etas, y)
    return out


def sweep_eta_bal(w, sp, n=101):
    etas = np.linspace(*ETA_BAL_SWEEP, n)
    out = {"x": etas.tolist(), "curves": {}, "breakeven": {}}
    for name, b in BASELINES.items():
        c = conv_loss(w, b, sp)
        y = np.array([100.0 * (1.0 - stacked_losses(
            w, replace(sp, eta_balancer=e))["avg_loss_w"] / c) for e in etas])
        out["curves"][name] = y.tolist()
        out["breakeven"][name] = zero_crossing(etas, y)
    return out


def sweep_r_total(w, sp, n=61):
    """Scale die/pkg/board together; r_link follows via link_length_ratio."""
    scales = np.logspace(np.log10(R_TOTAL_SWEEP[0] / R_TOTAL_DEFAULT),
                         np.log10(R_TOTAL_SWEEP[1] / R_TOTAL_DEFAULT), n)
    totals = scales * R_TOTAL_DEFAULT
    out = {"x_ohm": totals.tolist(), "curves": {}, "breakeven_ohm": {}}
    for name, b in BASELINES.items():
        y = []
        for s in scales:
            r = SegmentR(SegmentR().die * s, SegmentR().pkg * s, SegmentR().board * s)
            y.append(reduction(w, replace(sp, r=r), b, r))
        y = np.array(y)
        out["curves"][name] = y.tolist()
        out["breakeven_ohm"] = out["breakeven_ohm"] | {
            name: zero_crossing(totals, y)}
    return out


def sweep_r_link(w, sp, n=81):
    """Inter-GPU link resistance alone; die/pkg/board held at their defaults."""
    r_links = np.logspace(np.log10(2e-6), np.log10(2e-3), n)
    out = {"x_ohm": r_links.tolist(), "curves": {}, "crossover_ohm": {},
           "copper_mm2_at_length": {}}
    for name, b in BASELINES.items():
        c = conv_loss(w, b, sp)
        y = np.array([100.0 * (1.0 - stacked_losses(
            w, replace(sp, r_link=rl))["avg_loss_w"] / c) for rl in r_links])
        out["curves"][name] = y.tolist()
        xc = zero_crossing(r_links, y)
        out["crossover_ohm"][name] = xc
        if xc:
            out["copper_mm2_at_length"][name] = {
                f"{l} cm": busbar_area_mm2(xc, l / 100.0) for l in (5, 10, 20)}
    return out


def map_fe_bal(w, sp, baseline, n_fe=61, n_bal=41):
    fes = np.linspace(*ETA_FE_SWEEP, n_fe)
    bals = np.linspace(*ETA_BAL_SWEEP, n_bal)
    c = conv_loss(w, baseline, sp)
    Z = np.empty((n_bal, n_fe))
    for i, eb in enumerate(bals):
        for j, ef in enumerate(fes):
            s = stacked_losses(w, replace(sp, eta_front_end=ef,
                                          eta_balancer=eb))["avg_loss_w"]
            Z[i, j] = 100.0 * (1.0 - s / c)
    return fes, bals, Z


def map_fe_rlink(w, sp, baseline, n_fe=61, n_rl=41):
    fes = np.linspace(*ETA_FE_SWEEP, n_fe)
    rls = np.logspace(np.log10(5e-6), np.log10(1e-3), n_rl)
    c = conv_loss(w, baseline, sp)
    Z = np.empty((n_rl, n_fe))
    for i, rl in enumerate(rls):
        for j, ef in enumerate(fes):
            s = stacked_losses(w, replace(sp, eta_front_end=ef,
                                          r_link=rl))["avg_loss_w"]
            Z[i, j] = 100.0 * (1.0 - s / c)
    return fes, rls, Z


def tornado(w, sp, baseline):
    """Loss-reduction span induced by each assumption over its own range."""
    base = reduction(w, sp, baseline)
    rows = []

    def span(label, flag, values, fn, fmt):
        vals = [fn(v) for v in values]
        rows.append({"param": label, "flag": flag,
                     "lo": min(vals), "hi": max(vals),
                     "span": max(vals) - min(vals),
                     "at_lo": fmt(values[int(np.argmin(vals))]),
                     "at_hi": fmt(values[int(np.argmax(vals))])})

    span("eta_front_end 0.90-1.00", "[ASSERT]", [0.90, 0.95, 1.00],
         lambda e: reduction(w, replace(sp, eta_front_end=e), baseline),
         lambda v: f"{v:.3f}")
    span("eta_front_end 4:1 HW bracket", "[HW, wrong ratio]",
         list(ETA_FE_HW_BRACKET),
         lambda e: reduction(w, replace(sp, eta_front_end=e), baseline),
         lambda v: f"{v:.3f}")
    span("eta_balancer 0.777-0.881", "[SIM]", list(ETA_BAL_PUBLISHED),
         lambda e: reduction(w, replace(sp, eta_balancer=e), baseline),
         lambda v: f"{v:.3f}")
    span("SegmentR total 9-90 uOhm", "[ASSERT / HW-anchored]",
         [9e-6, 45e-6, 90e-6],
         lambda t: (lambda s: reduction(
             w, replace(sp, r=SegmentR(SegmentR().die * s, SegmentR().pkg * s,
                                       SegmentR().board * s)), baseline,
             SegmentR(SegmentR().die * s, SegmentR().pkg * s,
                      SegmentR().board * s)))(t / R_TOTAL_DEFAULT),
         lambda v: f"{v * 1e6:.0f} uOhm")
    span("link_length_ratio 1-8", "[ASSERT]", [1.0, 4.0, 8.0],
         lambda lr: reduction(w, replace(sp, link_length_ratio=lr), baseline),
         lambda v: f"x{v:.0f}")
    span("conventional baseline (4 published)", "[HW]..[ASSERT]",
         list(BASELINES.values()),
         lambda b: reduction(w, sp, b), lambda b: b.name)
    return base, rows


def _baseline_colors(names):
    cm = plt.get_cmap("viridis")(np.linspace(0.05, 0.78, len(names)))
    return dict(zip(names, cm))


def _shown(exclude=EXCLUDE_FROM_FIGS):
    return [n for n in BASELINES if n not in exclude]


def fig_eta_fe(out, results, windows):
    names = _shown()
    colors = _baseline_colors(names)
    fig, axes = plt.subplots(1, len(windows), figsize=(5.4 * len(windows), 4.6),
                             sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, tag in zip(axes, windows):
        d = results[tag]["eta_front_end"]
        x = np.array(d["x"]) * 100
        ax.axhline(0, color=plots.INK2, lw=1.1, zorder=3)
        ax.axvspan(ETA_FE_HW_BRACKET[0] * 100, ETA_FE_HW_BRACKET[1] * 100,
                   color=plots.BLUE_150, alpha=0.45, zorder=0)
        for name in names:
            y = np.array(d["curves"][name])
            ax.plot(x, y, lw=2.0, color=colors[name],
                    label=f"{name} {BASELINE_FLAGS[name]}")
            xc = d["breakeven"][name]
            if xc:
                ax.scatter([xc * 100], [0], s=48, color=colors[name], zorder=5,
                           edgecolor=plots.SURFACE, linewidth=1.1)
                ax.annotate(f"{xc * 100:.1f}%", (xc * 100, 0), fontsize=8,
                            color=plots.INK2, xytext=(3, -13),
                            textcoords="offset points")
        ax.axvline(ETA_FE_DEFAULT * 100, color=plots.ORANGE, lw=1.3, ls="--",
                   zorder=4)
        ax.set_title(f"{tag} window", fontsize=11)
        ax.set_xlabel("front-end converter efficiency (%)  [ASSERT]")
        ax.set_xlim(ETA_FE_SWEEP[0] * 100, ETA_FE_SWEEP[1] * 100)
    axes[0].set_ylabel("PDN loss reduction vs conventional (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color=plots.ORANGE, ls="--", lw=1.3),
                plt.Rectangle((0, 0), 1, 1, color=plots.BLUE_150, alpha=0.45)]
    labels += [f"model default {ETA_FE_DEFAULT * 100:.1f}% [ASSERT]",
               "48->12 V (4:1) hardware bracket [HW]"]
    fig.legend(handles, labels, ncol=2, loc="outside upper center",
               frameon=False, fontsize=9)
    fig.savefig(out)
    plt.close(fig)


def fig_eta_bal(out, results, windows):
    names = _shown()
    colors = _baseline_colors(names)
    fig, axes = plt.subplots(1, len(windows), figsize=(5.4 * len(windows), 4.6),
                             sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, tag in zip(axes, windows):
        d = results[tag]["eta_balancer"]
        x = np.array(d["x"]) * 100
        ax.axhline(0, color=plots.INK2, lw=1.1, zorder=3)
        ax.axvspan(ETA_BAL_PUBLISHED[0] * 100, ETA_BAL_PUBLISHED[1] * 100,
                   color=plots.BLUE_150, alpha=0.45, zorder=0)
        for name in names:
            ax.plot(x, d["curves"][name], lw=2.0, color=colors[name],
                    label=f"{name} {BASELINE_FLAGS[name]}")
        ax.axvline(ETA_BAL_DEFAULT * 100, color=plots.ORANGE, lw=1.3, ls="--")
        ax.set_title(f"{tag} window", fontsize=11)
        ax.set_xlabel("balancer efficiency (%)  [SIM]")
        ax.set_xlim(ETA_BAL_SWEEP[0] * 100, ETA_BAL_SWEEP[1] * 100)
    axes[0].set_ylabel("PDN loss reduction vs conventional (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color=plots.ORANGE, ls="--", lw=1.3),
                plt.Rectangle((0, 0), 1, 1, color=plots.BLUE_150, alpha=0.45)]
    labels += [f"model default {ETA_BAL_DEFAULT * 100:.1f}% (Zou off-chip CR-VRM)",
               "published range 77.7-88.1% [SIM]"]
    fig.legend(handles, labels, ncol=2, loc="outside upper center",
               frameon=False, fontsize=9)
    for ax in axes:
        ax.set_ylim(-60, 100)
    fig.savefig(out)
    plt.close(fig)


def fig_resistance(out, results, tag):
    names = _shown()
    colors = _baseline_colors(names)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True,
                                   layout="constrained")
    d = results[tag]["r_total"]
    x = np.array(d["x_ohm"]) * 1e6
    ax1.axhline(0, color=plots.INK2, lw=1.1, zorder=3)
    ax1.axvspan(R_TOTAL_PHILLIPS[0] * 1e6, R_TOTAL_PHILLIPS[1] * 1e6,
                color=plots.BLUE_150, alpha=0.45, zorder=0)
    for name in names:
        ax1.plot(x, d["curves"][name], lw=2.0, color=colors[name],
                 label=f"{name} {BASELINE_FLAGS[name]}")
    ax1.axvline(R_TOTAL_DEFAULT * 1e6, color=plots.ORANGE, lw=1.3, ls="--")
    ax1.axvline(R_TOTAL_FLOOR * 1e6, color=plots.MUTED, lw=1.1, ls=":")
    ax1.set_xscale("log")
    ax1.set_xlabel("die+pkg+board series resistance (uOhm)  [ASSERT]\n"
                   "(r_link follows via link_length_ratio = 4)")
    ax1.set_ylabel("PDN loss reduction vs conventional (%)")

    d = results[tag]["r_link"]
    x = np.array(d["x_ohm"]) * 1e6
    ax2.axhline(0, color=plots.INK2, lw=1.1, zorder=3)
    for k, name in enumerate(names):
        ax2.plot(x, d["curves"][name], lw=2.0, color=colors[name])
        xc = d["crossover_ohm"].get(name)
        if xc:
            ax2.scatter([xc * 1e6], [0], s=48, color=colors[name], zorder=5,
                        edgecolor=plots.SURFACE, linewidth=1.1)
            ax2.annotate(f"{name}: {xc * 1e6:.0f} uOhm", (xc * 1e6, 0),
                         fontsize=8, color=colors[name],
                         xytext=(6, -16 - 13 * k),
                         textcoords="offset points")
    ax2.axvline(SegmentR().board * LINK_RATIO_DEFAULT * 1e6, color=plots.ORANGE,
                lw=1.3, ls="--")
    ax2.set_xscale("log")
    ax2.set_xlabel("inter-GPU link resistance r_link (uOhm)  [ASSERT]\n"
                   "(die/pkg/board held at defaults)")
    ax2.set_ylim(-100, 100)

    handles, labels = ax1.get_legend_handles_labels()
    handles += [Line2D([], [], color=plots.ORANGE, ls="--", lw=1.3),
                Line2D([], [], color=plots.MUTED, ls=":", lw=1.1),
                plt.Rectangle((0, 0), 1, 1, color=plots.BLUE_150, alpha=0.45)]
    labels += ["model defaults (45 uOhm / 60 uOhm)",
               "Phillips flat-to-silicon floor ~9 uOhm [HW]",
               "Phillips target-Z range 28-45 uOhm [HW]"]
    fig.legend(handles, labels, ncol=3, loc="outside upper center",
               frameon=False, fontsize=8.5)
    fig.suptitle("")
    fig.savefig(out)
    plt.close(fig)


def _draw_map(ax, X, Y, Z, xlabel, ylabel, title, logy=False):
    vmax = float(np.nanmax(np.abs(np.clip(Z, -100, 100))))
    lev = np.linspace(-vmax, vmax, 41)
    # Reversed so that blue = the stack wins, red = the stack loses.
    cf = ax.contourf(X, Y, np.clip(Z, -vmax, vmax), levels=lev,
                     cmap=plots.DIVERGING.reversed(), extend="both")
    ax.contour(X, Y, Z, levels=[0], colors=[plots.INK], linewidths=2.0)
    for lv in (25, 50, 75):
        cs = ax.contour(X, Y, Z, levels=[lv], colors=[plots.INK2],
                        linewidths=0.8, linestyles=":")
        ax.clabel(cs, fmt="%d%%", fontsize=7.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5)
    ax.grid(False)
    if logy:
        ax.set_yscale("log")
    return cf


def fig_maps(out, results, windows, baseline_name):
    fig, axes = plt.subplots(2, len(windows),
                             figsize=(5.2 * len(windows), 8.6),
                             layout="constrained")
    axes = np.atleast_2d(axes.reshape(2, -1))
    cf = None
    for k, tag in enumerate(windows):
        m = results[tag]["map_fe_bal"]
        fes = np.array(m["eta_front_end"]) * 100
        bals = np.array(m["eta_balancer"]) * 100
        Z = np.array(m["reduction_pct"])
        ax = axes[0, k]
        cf = _draw_map(ax, fes, bals, Z,
                       "front-end efficiency (%)  [ASSERT]",
                       "balancer efficiency (%)  [SIM]",
                       f"{tag}: front-end x balancer")
        ax.axhspan(ETA_BAL_PUBLISHED[0] * 100, ETA_BAL_PUBLISHED[1] * 100,
                   facecolor="none", edgecolor=plots.INK2, lw=0.9, ls="--")
        ax.axvspan(ETA_FE_HW_BRACKET[0] * 100, ETA_FE_HW_BRACKET[1] * 100,
                   facecolor="none", edgecolor=plots.INK2, lw=0.9, ls="--")
        ax.scatter([ETA_FE_DEFAULT * 100], [ETA_BAL_DEFAULT * 100], s=70,
                   marker="o", color=plots.SURFACE, edgecolor=plots.INK,
                   linewidth=1.4, zorder=6)

        m = results[tag]["map_fe_rlink"]
        rls = np.array(m["r_link_ohm"]) * 1e6
        Z = np.array(m["reduction_pct"])
        ax = axes[1, k]
        _draw_map(ax, fes, rls, Z,
                  "front-end efficiency (%)  [ASSERT]",
                  "inter-GPU link resistance (uOhm)  [ASSERT]",
                  f"{tag}: front-end x link resistance", logy=True)
        ax.scatter([ETA_FE_DEFAULT * 100],
                   [SegmentR().board * LINK_RATIO_DEFAULT * 1e6], s=70,
                   marker="o", color=plots.SURFACE, edgecolor=plots.INK,
                   linewidth=1.4, zorder=6)
    cb = fig.colorbar(cf, ax=axes, shrink=0.75, pad=0.02)
    cb.set_label("PDN loss reduction vs conventional (%)")
    fig.suptitle(f"Stack vs {baseline_name} {BASELINE_FLAGS[baseline_name]}; "
                 "heavy line = break-even, marker = model defaults",
                 fontsize=10.5)
    fig.savefig(out)
    plt.close(fig)


def fig_tornado(out, results, tag, baseline_name):
    d = results[tag]["tornado"]
    base = d["base_reduction_pct"]
    rows = sorted(d["rows"], key=lambda r: r["span"])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.2, 0.62 * len(rows) + 2.2),
                           layout="constrained")
    ax.axvline(0, color=plots.INK2, lw=1.2, zorder=3)
    ax.axvline(base, color=plots.ORANGE, lw=1.3, ls="--", zorder=3,
               label=f"model defaults ({base:+.1f} %)")
    lo_all = min(r["lo"] for r in rows)
    hi_all = max(r["hi"] for r in rows)
    pad = 0.10 * (hi_all - lo_all)
    for i, r in enumerate(rows):
        lo, hi = r["lo"], r["hi"]
        color = plots.BLUE if lo > 0 else plots.ORANGE
        ax.barh(i, hi - lo, left=lo, height=0.55, color=color, alpha=0.85,
                zorder=2)
        ax.annotate(f"{lo:+.0f}", (lo, i), fontsize=8.5, color=plots.INK2,
                    xytext=(-4, 0), textcoords="offset points",
                    ha="right", va="center")
        ax.annotate(f"{hi:+.0f}", (hi, i), fontsize=8.5, color=plots.INK2,
                    xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center")
    ax.set_xlim(lo_all - pad, hi_all + pad)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['param']}  {r['flag']}" for r in rows], fontsize=9)
    ax.set_xlabel("PDN loss reduction vs conventional (%)")
    ax.set_title(f"{tag} window vs {baseline_name}: span of the headline "
                 "over each parameter's defensible range", fontsize=10.5)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def fig_window_convention(out, conv):
    """Trim convention and window choice as their own sensitivity term."""
    tags = list(conv)
    fig, ax = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    x = np.arange(len(tags))
    width = 0.38
    for i, (mode, color) in enumerate((("full", plots.BLUE),
                                       ("loaded_span", plots.ORANGE))):
        vals = [conv[t][mode]["reduction_pct"] for t in tags]
        ax.bar(x + (i - 0.5) * width, vals, width, color=color, alpha=0.9,
               label=f"{mode} window")
        for xi, v, t in zip(x + (i - 0.5) * width, vals, tags):
            ax.annotate(f"{v:+.1f}\n{conv[t][mode]['mean_w_per_gpu']:.0f} W/GPU",
                        (xi, v), fontsize=8, color=plots.INK2, ha="center",
                        va="bottom" if v >= 0 else "top",
                        xytext=(0, 3 if v >= 0 else -3),
                        textcoords="offset points")
    ax.axhline(0, color=plots.INK2, lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylabel("PDN loss reduction vs conventional (%)")
    ax.set_title("Window and trim convention at model defaults "
                 f"(vs {PRIMARY_BASELINE})", fontsize=10.5)
    ax.legend(fontsize=9)
    fig.savefig(out)
    plt.close(fig)


def run_window(w: PowerTrace, sp: StackParams, baseline_name: str) -> dict:
    b = BASELINES[baseline_name]
    res = {
        "n_samples": int(len(w.t)),
        "mean_w_per_gpu": float(w.power.mean()),
        "mean_abs_deviation_w": float(np.abs(w.deviation()).mean()),
        "defaults": {name: reduction(w, sp, bl) for name, bl in BASELINES.items()},
        "conventional_avg_loss_w": {name: conv_loss(w, bl, sp)
                                    for name, bl in BASELINES.items()},
        "stacked_avg_loss_w": stacked_losses(w, sp)["avg_loss_w"],
        "eta_front_end": sweep_eta_fe(w, sp),
        "eta_balancer": sweep_eta_bal(w, sp),
        "r_total": sweep_r_total(w, sp),
        "r_link": sweep_r_link(w, sp),
    }
    fes, bals, Z = map_fe_bal(w, sp, b)
    res["map_fe_bal"] = {"eta_front_end": fes.tolist(),
                         "eta_balancer": bals.tolist(),
                         "reduction_pct": Z.tolist()}
    fes, rls, Z = map_fe_rlink(w, sp, b)
    res["map_fe_rlink"] = {"eta_front_end": fes.tolist(),
                           "r_link_ohm": rls.tolist(),
                           "reduction_pct": Z.tolist()}
    base, rows = tornado(w, sp, b)
    res["tornado"] = {"baseline": baseline_name, "base_reduction_pct": base,
                      "rows": rows}
    return res


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?",
                    default=str(here.parent / "artifacts" / "dsv4pro_tp8"))
    ap.add_argument("out_dir", nargs="?",
                    default=str(here.parent / "results" / "power_analysis"
                                / "sensitivity"))
    ap.add_argument("--windows", default="decode,q90")
    ap.add_argument("--baseline", default=PRIMARY_BASELINE)
    ap.add_argument("--check-run", default=None,
                    help="second run directory for a robustness check")
    ap.add_argument("--check-windows", default="q90")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    windows = [t for t in args.windows.split(",") if t]
    sp = StackParams()
    trace = PowerTrace.load(args.run_dir)

    # Window / trim convention, reported as its own sensitivity term.
    convention = {}
    for tag in windows:
        w_full = trace.window(tag)
        w_trim = trim(w_full)
        convention[tag] = {
            m: {"n_samples": int(len(ww.t)),
                "mean_w_per_gpu": float(ww.power.mean()),
                "reduction_pct": reduction(ww, sp, BASELINES[args.baseline])}
            for m, ww in (("full", w_full), ("loaded_span", w_trim))}

    results = {tag: run_window(trace.window(tag), sp, args.baseline)
               for tag in windows}

    # Robustness check on a second model, at defaults only.
    check = {}
    if args.check_run:
        tr2 = PowerTrace.load(args.check_run)
        for tag in args.check_windows.split(","):
            if tag not in tr2.windows:
                continue
            w2 = tr2.window(tag)
            d = sweep_eta_fe(w2, sp, n=61)
            check[tag] = {
                "mean_w_per_gpu": float(w2.power.mean()),
                "defaults": {n: reduction(w2, sp, b) for n, b in BASELINES.items()},
                "eta_front_end_breakeven": d["breakeven"],
                "eta_balancer_span_pct": {
                    n: (reduction(w2, replace(sp, eta_balancer=ETA_BAL_PUBLISHED[1]), b)
                        - reduction(w2, replace(sp, eta_balancer=ETA_BAL_PUBLISHED[0]), b))
                    for n, b in BASELINES.items()},
            }

    payload = {
        "run_dir": args.run_dir,
        "baseline_for_maps": args.baseline,
        "window_convention": convention,
        "windows": results,
        "robustness_check": check,
        "parameter_ranges": {
            "eta_front_end": {"sweep": ETA_FE_SWEEP, "default": ETA_FE_DEFAULT,
                              "flag": "[ASSERT]",
                              "hw_bracket_4to1": ETA_FE_HW_BRACKET,
                              "note": "no published 7:1 48 V measurement"},
            "eta_balancer": {"sweep": ETA_BAL_SWEEP,
                             "published": ETA_BAL_PUBLISHED,
                             "ivory": ETA_BAL_IVORY,
                             "default": ETA_BAL_DEFAULT, "flag": "[SIM]",
                             "note": "Zou 4-domain 4.1 V stack; 8x0.85 V is an "
                                     "extrapolation (gap #7)"},
            "segment_r": {"default_total_ohm": R_TOTAL_DEFAULT,
                          "sweep_ohm": R_TOTAL_SWEEP,
                          "phillips_target_z_ohm": R_TOTAL_PHILLIPS,
                          "flag": "[ASSERT]",
                          "note": "no published on-die grid R (gap #4)"},
            "link_length_ratio": {"sweep": LINK_RATIO_SWEEP,
                                  "default": LINK_RATIO_DEFAULT,
                                  "flag": "[ASSERT]"},
        },
    }
    (out / "sweep.json").write_text(json.dumps(payload, indent=1))

    fig_eta_fe(out / "01_eta_front_end.png", results, windows)
    fig_eta_bal(out / "02_eta_balancer.png", results, windows)
    fig_resistance(out / "03_resistance.png", results, windows[0])
    fig_maps(out / "04_interaction_maps.png", results, windows, args.baseline)
    fig_tornado(out / "05_dominant_assumption.png", results, windows[0],
                args.baseline)
    fig_window_convention(out / "06_window_convention.png", convention)

    # ---- console summary ----
    print(f"run {args.run_dir}  baseline for maps: {args.baseline}\n")
    for tag in windows:
        r = results[tag]
        print(f"[{tag}] {r['n_samples']} samples, {r['mean_w_per_gpu']:.0f} W/GPU, "
              f"mean |dev| {r['mean_abs_deviation_w']:.1f} W")
        for name in BASELINES:
            be = r["eta_front_end"]["breakeven"][name]
            xc = r["r_link"]["crossover_ohm"].get(name)
            print(f"   {name:<24} default {r['defaults'][name]:+7.2f} %  "
                  f"eta_fe break-even {'n/a' if be is None else f'{be*100:6.2f} %'}  "
                  f"r_link crossover {'n/a' if not xc else f'{xc*1e6:6.0f} uOhm'}")
        print("   assumption spans (defensible ranges):")
        for row in sorted(r["tornado"]["rows"], key=lambda x: -x["span"]):
            print(f"      {row['param']:<38} {row['flag']:<22} "
                  f"{row['lo']:+7.1f} .. {row['hi']:+7.1f}  "
                  f"span {row['span']:6.1f} pts")
        print()
    print("window / trim convention:")
    for tag, d in convention.items():
        print(f"   {tag:<8} full {d['full']['reduction_pct']:+7.2f} % "
              f"({d['full']['mean_w_per_gpu']:.0f} W/GPU)   "
              f"loaded_span {d['loaded_span']['reduction_pct']:+7.2f} % "
              f"({d['loaded_span']['mean_w_per_gpu']:.0f} W/GPU)")
    if check:
        print("\nrobustness check:", args.check_run)
        for tag, d in check.items():
            print(f"   {tag:<8} {d['mean_w_per_gpu']:.0f} W/GPU")
            for name in BASELINES:
                be = d["eta_front_end_breakeven"][name]
                print(f"      {name:<24} default {d['defaults'][name]:+7.2f} %  "
                      f"eta_fe break-even "
                      f"{'n/a' if be is None else f'{be*100:6.2f} %'}  "
                      f"eta_bal span {d['eta_balancer_span_pct'][name]:+5.2f} pts")
    for p in sorted(out.glob("*")):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
