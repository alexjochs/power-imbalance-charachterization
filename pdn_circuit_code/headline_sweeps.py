#!/usr/bin/env python3
"""Two sweeps that pin the headline number: balancer standing loss, and how the conventional baselines are rated.

Usage:
    headline_sweeps.py [--light DIR] [--heavy DIR] [--out DIR]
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

from analyze_heavy import resolve_bench_spans
from vstack import plots
from vstack.converter import MAZUMDAR_BALANCER
from vstack.pdn import (BASELINES, ConvParams, StackParams,
                        conventional_losses, stacked_losses)
from vstack.traces import PowerTrace

plt.rcParams.update({"figure.dpi": 200, "savefig.bbox": "tight"})

A_FIXED = {
    "0.000_no_fixed": 0.0,
    "0.009_stillwell_ll": 0.009,
    "0.029_stillwell_ff": 0.029,
    "0.050_stillwell_hi": 0.050,
    "0.104_mazumdar": None,
}
A_FIXED["0.104_mazumdar"] = MAZUMDAR_BALANCER.a_fixed
# The band the board-scale measurement supports, for the figure.
MEASURED_BAND = (0.009, 0.029)
MEASURED_BAND_WIDE = (0.009, 0.050)

FLAT_ETA = (0.881, 0.777)         # the pre-existing flat-scalar sweep
P_MAX_SWEEP = (600.0, 800.0, 1000.0)
GPU_RATED_W = 600.0
PRIMARY_BASELINE = "two_stage_commercial"
BASELINE_FLAGS = {
    "zhu2024_direct": "[HW]",
    "two_stage_commercial": "[HW, composite]",
    "dpm_lightload_pwm": "[SIM]",
    "end_to_end_pessimistic": "[ASSERT]",
}


def load_windows(light_dir: Path, heavy_dir: Path) -> dict:
    out = {}
    light = PowerTrace.load(light_dir)
    for tag in ("decode", "q90"):
        out[f"light_{tag}"] = {
            "trace": light.window(tag),
            "source": f"{light_dir.name}, stamped nsys window '{tag}'",
        }
    heavy = PowerTrace.load(heavy_dir)
    spans = resolve_bench_spans(heavy_dir, heavy)
    for tag in ("decode", "prefill"):
        if tag not in spans:
            continue
        t0, t1 = spans[tag]
        out[f"heavy_{tag}_steady"] = {
            "trace": heavy.between(t0 + 90.0, t1 - 20.0),
            "source": f"{heavy_dir.name}, reconstructed {tag} bench span, "
                      f"steady phase [start+90 s, end-20 s]",
        }
    return out


def window_stats(w: PowerTrace) -> dict:
    dev = np.abs(w.deviation())
    return {
        "n_samples": int(len(w.t)),
        "mean_w_per_gpu": float(w.power.mean()),
        "util_of_600w_pct": 100.0 * float(w.power.mean()) / GPU_RATED_W,
        "shunt_w_per_gpu": {"mean": float(dev.mean()),
                            "p99": float(np.percentile(dev, 99)),
                            "max": float(dev.max())},
        "imbalance_fraction": float(dev.sum() / w.power.sum()),
    }


def ratings_for(w: PowerTrace) -> dict:
    """The three balancer ratings priced per window."""
    dev = np.abs(w.deviation())
    return {
        "250W": 250.0,
        "right_sized": float(np.ceil(dev.max())),
        "p99": float(np.ceil(np.percentile(dev, 99))),
    }


def conv_loss(w, baseline, p_max: float, use_physical: bool, sp: StackParams) -> dict:
    b = replace(baseline, p_max=p_max)
    c = conventional_losses(w, ConvParams(v_core=sp.v_core, r=sp.r, baseline=b,
                                          use_physical=use_physical))
    delivered = float(w.power.sum(axis=1).mean())
    return {"avg_loss_w": c["avg_loss_w"],
            "loss_fraction": c["loss_fraction"],
            "eta_eff": delivered / (delivered + c["avg_loss_w"]),
            "mean_load_fraction": float(w.power.mean()) / p_max}


def stack_row(w, sp: StackParams, c_loss: float) -> dict:
    s = stacked_losses(w, sp)
    return {"reduction_pct": 100.0 * (1.0 - s["avg_loss_w"] / c_loss),
            "stacked_avg_loss_w": s["avg_loss_w"],
            "balancer_avg_loss_w": s["breakdown_avg_w"]["balancer"],
            "eta_balancer_eff": s["eta_balancer_eff"],
            "overload_frac": s["balancer_overload_frac"]}


def balancer_variant(sp: StackParams, a_fixed: float, p_rated: float) -> StackParams:
    m = MAZUMDAR_BALANCER.with_fixed(a_fixed).rescaled(p_rated)
    return replace(sp, use_physical_balancer=True, balancer_model=m,
                   balancer_p_max=p_rated)


def sweep_balancer(w, sp: StackParams) -> dict:
    """Sweep 1: a_fixed x balancer rating x baseline x converter model."""
    rat = ratings_for(w)
    out = {"ratings_w": rat, "flat": {}, "curve": {}}
    for mode, phys in (("interpolated", False), ("physical", True)):
        spm = replace(sp, use_physical=phys)
        closs = {n: conv_loss(w, b, b.p_max, phys, sp)["avg_loss_w"]
                 for n, b in BASELINES.items()}
        out["flat"][mode] = {
            f"eta_{e:.3f}": {n: stack_row(w, replace(spm, eta_balancer=e), c)
                             for n, c in closs.items()}
            for e in FLAT_ETA}
        out["curve"][mode] = {}
        for key, a in A_FIXED.items():
            out["curve"][mode][key] = {}
            for rname, p_rated in rat.items():
                spb = balancer_variant(spm, a, p_rated)
                out["curve"][mode][key][rname] = {
                    n: stack_row(w, spb, c) for n, c in closs.items()}
    return out


def sweep_a_fixed_fine(w, sp: StackParams, baseline_name: str,
                       n: int = 45) -> dict:
    """Continuous a_fixed axis for the figure, one curve per rating."""
    b = BASELINES[baseline_name]
    c = conv_loss(w, b, b.p_max, False, sp)["avg_loss_w"]
    xs = np.linspace(0.0, 0.11, n)
    rat = ratings_for(w)
    curves, breakeven = {}, {}
    for rname, p_rated in rat.items():
        y = np.array([stack_row(w, balancer_variant(sp, float(a), p_rated),
                                c)["reduction_pct"] for a in xs])
        curves[rname] = y.tolist()
        k = np.nonzero(np.diff(np.sign(y)))[0]
        breakeven[rname] = (float(xs[k[0]] + (xs[k[0] + 1] - xs[k[0]])
                                  * (0.0 - y[k[0]]) / (y[k[0] + 1] - y[k[0]]))
                            if len(k) else None)
    return {"a_fixed": xs.tolist(), "ratings_w": rat, "curves": curves,
            "breakeven_a_fixed": breakeven,
            "flat_881_reduction_pct": stack_row(
                w, replace(sp, eta_balancer=0.881), c)["reduction_pct"]}


def sweep_p_max(w, sp: StackParams) -> dict:
    """Sweep 2: conventional p_max x baseline x converter model x FE sizing."""
    out = {"baselines": {}, "stack": {}}
    for mode, phys in (("interpolated", False), ("physical", True)):
        spm = replace(sp, use_physical=phys)
        out["stack"][mode] = {}
        for sizing in ("tied", "untied"):
            out["stack"][mode][sizing] = {}
            for p_max in P_MAX_SWEEP:
                fe = sp.n_stack * p_max if sizing == "tied" else 4800.0
                s = stacked_losses(w, replace(spm, front_end_p_rated=fe))
                out["stack"][mode][sizing][f"{p_max:.0f}W"] = {
                    "front_end_p_rated_w": fe,
                    "avg_loss_w": s["avg_loss_w"],
                    "eta_front_end_eff": s["eta_front_end_eff"]}
        out["baselines"][mode] = {}
        for name, b in BASELINES.items():
            out["baselines"][mode][name] = {}
            for p_max in P_MAX_SWEEP:
                c = conv_loss(w, b, p_max, phys, sp)
                row = dict(c)
                for sizing in ("tied", "untied"):
                    sl = out["stack"][mode][sizing][f"{p_max:.0f}W"]["avg_loss_w"]
                    row[f"reduction_pct_{sizing}"] = 100.0 * (1.0 - sl / c["avg_loss_w"])
                out["baselines"][mode][name][f"{p_max:.0f}W"] = row
    return out


def _window_colors(tags):
    cm = plt.get_cmap("viridis")(np.linspace(0.05, 0.78, len(tags)))
    return dict(zip(tags, cm))


def fig_a_fixed(out_path, res, tags, baseline_name):
    colors = _window_colors(tags)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), sharey=True,
                             layout="constrained")
    panels = (("250W", "(a) balancer rated 250 W (model default)"),
              ("right_sized", "(b) balancer right-sized to the window's "
                              "worst-case shunt"))
    for ax, (rname, title) in zip(axes, panels):
        ax.axhline(0, color=plots.INK2, lw=1.1, zorder=4)
        ax.axvspan(MEASURED_BAND_WIDE[0] * 100, MEASURED_BAND_WIDE[1] * 100,
                   color=plots.BLUE_150, alpha=0.30, lw=0, zorder=0)
        ax.axvspan(MEASURED_BAND[0] * 100, MEASURED_BAND[1] * 100,
                   color=plots.BLUE_150, alpha=0.65, lw=0, zorder=1)
        for k, tag in enumerate(tags):
            d = res[tag]["a_fixed_fine"]
            x = np.array(d["a_fixed"]) * 100
            lbl = (f"{tag} ({res[tag]['stats']['mean_w_per_gpu']:.0f} W/GPU"
                   + (f", {d['ratings_w'][rname]:.0f} W balancer)"
                      if rname != "250W" else ")"))
            ax.plot(x, d["curves"][rname], lw=2.0, color=colors[tag],
                    zorder=3, label=lbl)
            ax.axhline(d["flat_881_reduction_pct"], color=colors[tag], lw=1.0,
                       ls=":", zorder=2)
            xc = d["breakeven_a_fixed"][rname]
            if xc is not None:
                ax.scatter([xc * 100], [0], s=42, color=colors[tag], zorder=6,
                           edgecolor=plots.SURFACE, linewidth=1.1)
                ax.annotate(f"{xc * 100:.1f} %", (xc * 100, 0), fontsize=8,
                            color=colors[tag], xytext=(3, 6 + 12 * k),
                            textcoords="offset points")
        ax.axvline(MAZUMDAR_BALANCER.a_fixed * 100, color=plots.ORANGE, lw=1.3,
                   ls="--", zorder=4)
        ax.set_xlim(0, 11)
        ax.set_xlabel("balancer zero-imbalance loss $a_{fixed}$ (% of its rating)")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("PDN loss reduction vs conventional (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [plt.Rectangle((0, 0), 1, 1, color=plots.BLUE_150, alpha=0.65),
                plt.Rectangle((0, 0), 1, 1, color=plots.BLUE_150, alpha=0.30),
                Line2D([], [], color=plots.ORANGE, ls="--", lw=1.3),
                Line2D([], [], color=plots.MUTED, ls=":", lw=1.0)]
    labels += ["board-scale measured band 0.9-2.9 % [HW]\n"
               "(Stillwell 2020: hysteretic LL .. fixed-freq, 3 W rating)",
               "widened to 5.0 % (same loss vs the 1.72 W swept max)",
               "Mazumdar 2013 as published, 10.4 % [SIM, 0.12 W stage]",
               "flat scalar 88.1 % (model default, no standing term)"]
    fig.legend(handles, labels, ncol=2, loc="outside upper center",
               frameon=False, fontsize=8.5)
    fig.suptitle(f"Balancer standing loss vs the headline (baseline "
                 f"{baseline_name} {BASELINE_FLAGS[baseline_name]}, "
                 "interpolated converter model)\n"
                 "load-dependent part of the Mazumdar curve held fixed; only "
                 "the zero-imbalance term is swept", fontsize=10, y=-0.02)
    fig.savefig(out_path)
    plt.close(fig)


def fig_p_max(out_path, res, tags):
    names = list(BASELINES)
    cm = plt.get_cmap("viridis")(np.linspace(0.05, 0.78, len(names)))
    colors = dict(zip(names, cm))
    fig, axes = plt.subplots(1, len(tags), figsize=(4.3 * len(tags), 4.8),
                             sharey=True, layout="constrained")
    axes = np.atleast_1d(axes)
    x = np.array(P_MAX_SWEEP)
    for ax, tag in zip(axes, tags):
        d = res[tag]["p_max"]["baselines"]
        ax.axhline(0, color=plots.INK2, lw=1.1, zorder=4)
        ax.axvline(GPU_RATED_W, color=plots.BASE, lw=1.2, zorder=0)
        for name in names:
            for mode, ls, mk in (("interpolated", "-", "o"),
                                 ("physical", "--", "s")):
                y = [d[mode][name][f"{p:.0f}W"]["reduction_pct_untied"] for p in x]
                ax.plot(x, y, ls=ls, marker=mk, ms=4, lw=1.8,
                        color=colors[name],
                        label=f"{name} {BASELINE_FLAGS[name]}"
                        if mode == "interpolated" else None)
        ax.set_xticks(x)
        ax.set_xlabel("conventional converter rating $p_{max}$ (W/GPU)")
        ax.set_title(f"{tag}\n{res[tag]['stats']['mean_w_per_gpu']:.0f} W/GPU "
                     f"({res[tag]['stats']['util_of_600w_pct']:.0f} % of the "
                     "600 W board)", fontsize=9.5)
    axes[0].set_ylabel("PDN loss reduction vs conventional (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color=plots.MUTED, ls="-", marker="o", ms=4),
                Line2D([], [], color=plots.MUTED, ls="--", marker="s", ms=4),
                Line2D([], [], color=plots.BASE, lw=1.2)]
    labels += ["interpolated converter model",
               "physical converter model",
               "H200 NVL board rating 600 W"]
    fig.legend(handles, labels, ncol=3, loc="outside upper center",
               frameon=False, fontsize=8.5)
    fig.suptitle("Conventional baseline rating: the captures sit at 18-36 % of "
                 "a 1000 W converter and 31-60 % of a 600 W one\n"
                 "(balancer at the flat-scalar default 88.1 % and the stack's "
                 "front end held at 8 x 600 W, so only the baseline's rating "
                 "moves)", fontsize=10, y=-0.03)
    fig.savefig(out_path)
    plt.close(fig)


def check_with_fixed() -> dict:
    """with_fixed must reproduce the two existing endpoints exactly."""
    x = np.linspace(0.0, 1.2, 97)
    base = MAZUMDAR_BALANCER
    same = base.with_fixed(base.a_fixed)
    zero = base.with_fixed(0.0)
    d_pub = float(np.abs(same.loss_frac_at(x) - base.loss_frac_at(x)).max())
    d_nof = float(np.abs(zero.loss_frac_at(x)
                         - base.without_fixed().loss_frac_at(x)).max())
    return {"max_abs_diff_vs_published_curve": d_pub,
            "max_abs_diff_vs_without_fixed": d_nof,
            "bit_identical": d_pub == 0.0 and d_nof == 0.0}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", default=str(here.parent / "artifacts" / "dsv4pro_tp8"))
    ap.add_argument("--heavy", default=str(here.parent / "artifacts" / "dsv4pro_heavy"))
    ap.add_argument("--out", default=str(here.parent / "results" / "power_analysis"
                                         / "headline_sweeps"))
    ap.add_argument("--baseline", default=PRIMARY_BASELINE)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sp = StackParams()

    chk = check_with_fixed()
    print("with_fixed() endpoint check: published curve reproduced to "
          f"{chk['max_abs_diff_vs_published_curve']:.1e}, without_fixed() to "
          f"{chk['max_abs_diff_vs_without_fixed']:.1e} "
          f"({'bit-identical' if chk['bit_identical'] else 'MISMATCH'})\n")

    wins = load_windows(Path(args.light), Path(args.heavy))
    res = {}
    for tag, d in wins.items():
        w = d["trace"]
        res[tag] = {
            "source": d["source"],
            "stats": window_stats(w),
            "balancer": sweep_balancer(w, sp),
            "a_fixed_fine": sweep_a_fixed_fine(w, sp, args.baseline),
            "p_max": sweep_p_max(w, sp),
        }
    tags = list(res)

    # ---- console: windows ----
    print("windows")
    for tag in tags:
        s = res[tag]["stats"]
        r = res[tag]["balancer"]["ratings_w"]
        print(f"  {tag:<20} {s['n_samples']:>5} samples  "
              f"{s['mean_w_per_gpu']:6.1f} W/GPU ({s['util_of_600w_pct']:4.1f} % "
              f"of 600 W)  shunt mean {s['shunt_w_per_gpu']['mean']:5.1f} / p99 "
              f"{s['shunt_w_per_gpu']['p99']:5.1f} / max "
              f"{s['shunt_w_per_gpu']['max']:5.1f} W  "
              f"imbalance {100*s['imbalance_fraction']:.2f} %  "
              f"ratings {r['p99']:.0f}/{r['right_sized']:.0f}/250 W")
        print(f"      {res[tag]['source']}")

    # ---- console: sweep 1 ----
    print(f"\n{'='*100}\nSWEEP 1  balancer standing loss, baseline "
          f"{args.baseline}, interpolated converter model\n{'='*100}")
    hdr = f"{'variant':<26}{'rating':>10}" + "".join(f"{t:>22}" for t in tags)
    print(hdr)
    for e in FLAT_ETA:
        cells = "".join(
            f"{res[t]['balancer']['flat']['interpolated'][f'eta_{e:.3f}'][args.baseline]['reduction_pct']:>+22.1f}"
            for t in tags)
        print(f"{'flat scalar ' + f'{e:.3f}':<26}{'n/a':>10}{cells}")
    for key in A_FIXED:
        for rname in ("250W", "right_sized", "p99"):
            cells = ""
            for t in tags:
                v = res[t]["balancer"]["curve"]["interpolated"][key][rname][args.baseline]
                cells += f"{v['reduction_pct']:>+22.1f}"
            rat = " / ".join(
                f"{res[t]['balancer']['ratings_w'][rname]:.0f}" for t in tags) \
                if rname != "250W" else "250"
            note = ""
            if rname == "p99":
                ov = [res[t]["balancer"]["curve"]["interpolated"][key][rname]
                      [args.baseline]["overload_frac"] for t in tags]
                note = ("   overloaded on "
                        + "/".join(f"{100*o:.1f}" for o in ov) + " % of samples")
            print(f"{key:<26}{rat:>10}{cells}{note}")
        print()

    print("break-even a_fixed (headline crosses zero), interpolated model, "
          f"{args.baseline}:")
    for t in tags:
        d = res[t]["a_fixed_fine"]["breakeven_a_fixed"]
        cells = "  ".join(
            f"{r}: " + ("none in 0-11 %" if v is None else f"{100*v:.1f} %")
            for r, v in d.items())
        print(f"  {t:<22}{cells}")

    print("balancer effective efficiency and standing cost "
          f"(a_fixed rows, {args.baseline}, 250 W rating):")
    for key in A_FIXED:
        cells = ""
        for t in tags:
            v = res[t]["balancer"]["curve"]["interpolated"][key]["250W"][args.baseline]
            cells += (f"  {t}: {v['balancer_avg_loss_w']:6.1f} W node "
                      f"(eta_bal {100*v['eta_balancer_eff']:5.1f} %)")
        print(f"  {key:<24}{cells}")

    # ---- console: sweep 2 ----
    print(f"\n{'='*100}\nSWEEP 2  conventional converter rating p_max\n{'='*100}")
    for mode, sizing in (("interpolated", "untied"), ("physical", "untied"),
                         ("physical", "tied")):
        fe = ("stack front end held at 8 x 600 W -- only the baseline's "
              "rating moves" if sizing == "untied"
              else "stack front end sized consistently at 8 x p_max")
        print(f"\n-- {mode} converter model, {fe} --")
        print(f"{'window':<20}{'baseline':<24}"
              + "".join(f"{f'{p:.0f} W':>26}" for p in P_MAX_SWEEP)
              + f"{'600-1000 (pts)':>16}")
        for t in tags:
            for name in BASELINES:
                d = res[t]["p_max"]["baselines"][mode][name]
                cells = ""
                for p in P_MAX_SWEEP:
                    v = d[f"{p:.0f}W"]
                    cells += (f"{v[f'reduction_pct_{sizing}']:>+9.1f} % "
                              f"(eta {100*v['eta_eff']:4.1f}, x "
                              f"{100*v['mean_load_fraction']:4.1f})")
                delta = (d["600W"][f"reduction_pct_{sizing}"]
                         - d["1000W"][f"reduction_pct_{sizing}"])
                print(f"{t:<20}{name:<24}{cells}{delta:>+16.1f}")
            print()

    print("front-end sizing, physical model only (tied 8 x p_max vs untied "
          "8 x 600 W), effect on the headline in points:")
    for t in tags:
        for p in P_MAX_SWEEP:
            d = res[t]["p_max"]["baselines"]["physical"][PRIMARY_BASELINE][f"{p:.0f}W"]
            s = res[t]["p_max"]["stack"]["physical"]
            print(f"  {t:<20} p_max {p:>6.0f} W  tied "
                  f"{d['reduction_pct_tied']:+6.1f} %  untied "
                  f"{d['reduction_pct_untied']:+6.1f} %  "
                  f"(eta_FE {100*s['tied'][f'{p:.0f}W']['eta_front_end_eff']:.2f} "
                  f"vs {100*s['untied'][f'{p:.0f}W']['eta_front_end_eff']:.2f} %)")

    fig_a_fixed(out / "01_balancer_a_fixed.png", res, tags, args.baseline)
    fig_p_max(out / "02_baseline_p_max.png", res, tags)

    (out / "headline_sweeps.json").write_text(json.dumps({
        "baseline_for_figures": args.baseline,
        "with_fixed_endpoint_check": chk,
        "a_fixed_variants": A_FIXED,
        "a_fixed_provenance": {
            "0.000_no_fixed": "lower bracket "
                              "[ASSERT]: balancer with a true zero-load state",
            "0.009_stillwell_ll": "[HW+FW]: 26.5 mW (Fig. 17 "
                                  "hysteretic floor 15.7 mW + Case 1 residual "
                                  "10.8 mW) against the 3.0 W design rating",
            "0.029_stillwell_ff": "[HW]: Case 1 measured "
                                  "85.8 mW at zero mismatch against the 3.0 W "
                                  "design rating",
            "0.050_stillwell_hi": "[HW]: the same 85.8 mW against "
                                  "the 1.72 W largest processed power swept",
            "0.104_mazumdar": "[SIM]: Mazumdar 2013 Fig. 6b at zero "
                              "imbalance, 0.12 W on-chip stage",
        },
        "chip_scale_cross_check": "[HW-derived]: Tong 2016 40 nm "
                                  "silicon puts a running on-chip SC balancer "
                                  "at a = 0.061-0.112 of a 22-30 mW rating, "
                                  "confirming the Mazumdar value is not a "
                                  "simulation artefact at chip scale and that "
                                  "the chip->board fall is real",
        "a_fixed_imposition": "BalancerCurve.with_fixed(): rigid shift of the "
                              "piecewise-linear loss curve, "
                              "loss_frac[i] - loss_frac[0] + a_fixed, so "
                              "P_loss(0)/P_rated equals the target exactly and "
                              "every measured load-dependent increment is "
                              "preserved",
        "flat_eta_sweep": list(FLAT_ETA),
        "p_max_sweep_w": list(P_MAX_SWEEP),
        "front_end_sizing": {
            "tied": "front_end_p_rated = n_stack * p_max",
            "untied": "front_end_p_rated = 4800 W (model default, 8 x 600 W)",
            "note": "front-end sizing only affects the physical converter "
                    "model; the interpolated path prices the front end with "
                    "the flat eta_front_end scalar",
        },
        "model_defaults": {
            "eta_balancer": sp.eta_balancer,
            "eta_front_end": sp.eta_front_end,
            "balancer_p_max_w": sp.balancer_p_max,
            "front_end_p_rated_w": sp.front_end_p_rated,
            "r_total_ohm": sp.r.total,
            "r_link_ohm": sp.r_link_eff,
        },
        "windows": res,
    }, indent=1))
    for p in sorted(out.glob("*")):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
