#!/usr/bin/env python3
"""Fit per-kernel power weights against the 20 Hz NVML trace.

Usage: fit_kernel_weights.py RUN_DIR [--fit prefill,q90] [--holdout decode]
                                     [--top 12] [--basis busy|occ]
                                     [--anchor kernel_prices.json]
                                     [--anchor-price NAME=WATTS ...] [--cap W]
                                     [--temp-slope W_PER_C | --fit-temp]
                                     [--compare OLD_FIT_JSON] [--out JSON]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from vstack.kernels import (kernel_dual_activity_bins, session_epoch_s, nnls,
                            top_kernels)
from vstack.traces import PowerTrace

NVML_LAG_S = 0.10
IDLE_FLOOR_W = (94.6, 101.0)


def window_path(run_dir: str, tag: str) -> str:
    return glob.glob(f"{run_dir}/kernels_*_{tag}.csv.gz")[0]


def load_window(run_dir: str, tag: str, names: list[str], trace: PowerTrace,
                cache_dir: str | None, span_settle_s: float = 0.0):
    csv_path = window_path(run_dir, tag)
    meta_path = csv_path.replace(".csv.gz", ".meta.json")
    epoch = session_epoch_s(meta_path)
    meta0 = json.loads(Path(meta_path).read_text())
    n_rows = meta0.get("kernel_rows", 1)
    if n_rows == 0:
        spans = [(a, b) for a, b in meta0["burst_window"]["spans_ns"]]
        edges = np.concatenate([np.arange(a, b, 50e6) for a, b in spans])
        t_s = (edges + 25e6) / 1e9
        devs = [str(g) for g in trace.gpus]
        labels = list(names) + ["rest"]
        busy = np.zeros((len(t_s), len(devs), len(labels)))
        occ = np.zeros_like(busy)
    else:
        t_s, busy, occ, devs, labels = kernel_dual_activity_bins(
            csv_path, names, bin_ms=50.0, cache_dir=cache_dir)

    spans = None
    meta = json.loads(Path(meta_path).read_text())
    if "burst_window" in meta:
        spans = [(a, b) for a, b in meta["burst_window"]["spans_ns"]]
    keep = np.ones(len(t_s), bool)
    if spans:
        ns = t_s * 1e9
        keep = np.zeros(len(t_s), bool)
        for a, b in spans:
            keep |= (ns >= a + span_settle_s * 1e9) & (ns < b)
    t_s, busy, occ = t_s[keep], busy[keep], occ[keep]

    t_wall = epoch + NVML_LAG_S + t_s
    p = np.stack([np.interp(t_wall, trace.t, trace.power[:, trace.gpus.index(d)])
                  for d in devs], axis=1)
    temp = None
    if trace.temp is not None:
        temp = np.stack([np.interp(t_wall, trace.t,
                                   trace.temp[:, trace.gpus.index(d)])
                         for d in devs], axis=1)
    return {"tag": tag, "t": t_wall, "busy": busy, "occ": occ, "p": p,
            "temp": temp, "devs": devs, "labels": labels,
            "n_bins_dropped": int((~keep).sum()), "spans": spans}


def resolve_anchors(price_json: str, labels: list[str], fit_wins,
                    overrides=None):
    """Map measured prices onto the serving trace's kernel names."""
    cal = json.loads(Path(price_json).read_text()) if price_json else None
    prices = cal["prices"] if cal else {}
    overrides = overrides or {}
    basis_key = "w_per_busy"
    anchor = np.full(len(labels), np.nan)
    report = []
    for i, name in enumerate(labels):
        if name not in prices and name not in overrides:
            continue
        b = sum(float(w["busy"][:, :, i].sum()) for w in fit_wins)
        o = sum(float(w["occ"][:, :, i].sum()) for w in fit_wins)
        occ_serving = o / b if b > 0 else None
        if name in overrides:
            anchor[i] = overrides[name]
            report.append({
                "kernel": name,
                "shape": "--anchor-price",
                "price_w_per_busy": overrides[name],
                "price_w_per_occ": None,
                "calibration_mean_occupancy": None,
                "serving_mean_occupancy": occ_serving,
                "alternatives": {},
            })
            continue
        if b <= 0:
            continue
        shapes = prices[name]
        shape = min(shapes, key=lambda s: abs(shapes[s]["mean_occupancy"]
                                              - occ_serving))
        anchor[i] = shapes[shape][basis_key]
        report.append({
            "kernel": name,
            "shape": shape,
            "price_w_per_busy": shapes[shape]["w_per_busy"],
            "price_w_per_occ": shapes[shape]["w_per_occ"],
            "calibration_mean_occupancy": shapes[shape]["mean_occupancy"],
            "serving_mean_occupancy": occ_serving,
            "alternatives": {s: {"w_per_busy": v["w_per_busy"],
                                 "mean_occupancy": v["mean_occupancy"]}
                             for s, v in shapes.items()},
        })
    return anchor, report, cal


class TempTerm:
    """Leakage-vs-die-temperature term, referenced to the fit windows."""

    def __init__(self, t_ref, slope=None):
        self.t_ref = np.asarray(t_ref, float)
        self.slope = None if slope is None else float(slope)

    @property
    def n_cols(self) -> int:
        return 1 if self.slope is None else 0

    def delta(self, win):
        """(bins, gpus) die temperature minus this GPU's reference."""
        if win.get("temp") is None:
            raise ValueError(
                f"window {win['tag']!r} carries no temperature; load the trace "
                "with PowerTrace.load(..., with_temp=True)")
        ref = np.array([self.t_ref[int(d)] for d in win["devs"]])
        return win["temp"] - ref[None, :]

    def watts(self, win):
        return self.slope * self.delta(win)


def reference_temperature(fit_wins, n_gpu_total):
    """Per-GPU mean die temperature over the fit windows, by NVML index."""
    tot = np.zeros(n_gpu_total)
    cnt = np.zeros(n_gpu_total)
    for w in fit_wins:
        for g, d in enumerate(w["devs"]):
            tot[int(d)] += float(w["temp"][:, g].sum())
            cnt[int(d)] += w["temp"].shape[0]
    ref = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    if np.isnan(ref).any():
        ref = np.where(np.isnan(ref), np.nanmean(ref), ref)
    return ref


def design(win, basis: str, n_gpu_total: int, free_ix, anchor_vec,
           idle_fixed=None, temp=None):
    """Rows = (bin, gpu); cols = [free kernel activities | per-GPU idle one-hot]."""
    act, p, devs = win[basis], win["p"], win["devs"]
    nb, ng, _ = act.shape
    nf = len(free_ix)
    n_int = 0 if idle_fixed is not None else n_gpu_total
    n_t = 0 if temp is None else temp.n_cols
    X = np.zeros((nb * ng, nf + n_int + n_t))
    y = np.zeros(nb * ng)
    fixed = np.nan_to_num(anchor_vec)
    dT = None if temp is None else temp.delta(win)
    for g, d in enumerate(devs):
        rows = slice(g * nb, (g + 1) * nb)
        X[rows, :nf] = act[:, g, free_ix]
        if idle_fixed is None:
            X[rows, nf + int(d)] = 1.0
        y[rows] = p[:, g] - act[:, g, :] @ fixed
        if idle_fixed is not None:
            y[rows] -= idle_fixed
        if temp is not None:
            if temp.slope is None:
                X[rows, nf + n_int] = dT[:, g]
            else:
                y[rows] -= temp.slope * dT[:, g]
    return X, y


def predict(win, basis, w, idle, temp=None):
    idle_v = np.array([idle[int(d)] for d in win["devs"]])
    out = win[basis] @ w + idle_v[None, :]
    if temp is not None and temp.slope:
        out = out + temp.watts(win)
    return out


def score(win, basis, w, idle, temp=None):
    pred = predict(win, basis, w, idle, temp)
    meas = win["p"]
    out = {}
    for g, d in enumerate(win["devs"]):
        a, b = pred[:, g], meas[:, g]
        out[str(d)] = {
            "r": round(float(np.corrcoef(a, b)[0, 1]), 3)
            if a.std() > 0 and b.std() > 0 else None,
            "mae_w": round(float(np.abs(a - b).mean()), 1),
            "energy_ratio": round(float(a.sum() / b.sum()), 3),
            "sd_ratio": round(float(a.std() / b.std()), 2) if b.std() > 0 else None,
        }
    agg = {
        "mean_r": float(np.nanmean([v["r"] for v in out.values()
                                    if v["r"] is not None])),
        "mean_mae_w": float(np.mean([v["mae_w"] for v in out.values()])),
        "mean_bias_w": float((pred - meas).mean()),
        "mean_energy_ratio": float(np.mean([v["energy_ratio"] for v in out.values()])),
        "mean_sd_ratio": float(np.mean([v["sd_ratio"] for v in out.values()
                                        if v["sd_ratio"] is not None])),
        "measured_mean_w": float(meas.mean()),
        "measured_sd_w": float(meas.std()),
    }
    return agg, out


def residual_structure(win, basis, w, idle, labels, n=8, temp=None):
    """Which kernels the residual still tracks, for a window."""
    resid = (win["p"] - predict(win, basis, w, idle, temp)).ravel(order="F")
    act = win[basis]
    rows = []
    for i, lab in enumerate(labels):
        a = act[:, :, i].ravel(order="F")
        if a.std() <= 0 or resid.std() <= 0:
            continue
        rows.append({"kernel": lab,
                     "r_with_residual": round(float(np.corrcoef(a, resid)[0, 1]), 3),
                     "mean_activity": round(float(a.mean()), 4)})
    rows.sort(key=lambda r: -abs(r["r_with_residual"]))
    return {"mean_residual_w": round(float(resid.mean()), 1),
            "sd_residual_w": round(float(resid.std()), 1),
            "top_correlates": rows[:n]}


def nnls_capped(X, y, cap, n_bounded):
    """NNLS with the first n_bounded coefficients also bounded above by `cap`."""
    at_cap = np.zeros(X.shape[1], bool)
    for _ in range(n_bounded + 1):
        free = ~at_cap
        coef = np.zeros(X.shape[1])
        coef[at_cap] = cap
        coef[free] = nnls(X[:, free], y - X[:, at_cap] @ coef[at_cap])
        over = coef > cap
        over[n_bounded:] = False
        if not (over & ~at_cap).any():
            return coef, at_cap[:n_bounded]
        at_cap |= over
    return coef, at_cap[:n_bounded]


def fit_variant(fit_wins, basis, labels, n_gpu, anchor_vec=None,
                idle_fixed=None, cap=None, temp=None):
    """One NNLS solve. Returns (weights over all labels, per-GPU intercepts)."""
    if anchor_vec is None:
        anchor_vec = np.full(len(labels), np.nan)
    free_ix = [i for i in range(len(labels)) if not np.isfinite(anchor_vec[i])]
    Xy = [design(w, basis, n_gpu, free_ix, anchor_vec, idle_fixed, temp)
          for w in fit_wins]
    X = np.vstack([x for x, _ in Xy])
    y = np.concatenate([yy for _, yy in Xy])
    if cap is None:
        coef = nnls(X, y)
        capped = np.zeros(len(free_ix), bool)
    else:
        coef, capped = nnls_capped(X, y, cap, len(free_ix))
    w = np.nan_to_num(anchor_vec)
    w[free_ix] = coef[:len(free_ix)]
    n_int = 0 if idle_fixed is not None else n_gpu
    idle = (np.full(n_gpu, idle_fixed) if idle_fixed is not None
            else coef[len(free_ix):len(free_ix) + n_int])
    if temp is not None and temp.slope is None:
        temp.slope = float(coef[len(free_ix) + n_int])
    capped_names = [labels[i] for i, c in zip(free_ix, capped) if c]
    return w, idle, free_ix, X.shape[0], capped_names


def figure(out_path, wins, fit_tags, variants, anchor_report=None):
    """Reconstruction overlay per variant and window, plus intercepts/prices."""
    import matplotlib.pyplot as plt
    from vstack import plots

    ncol = len(variants)
    n = len(wins)
    labels = wins[0]["labels"]
    palette = [plots.MUTED, plots.ORANGE, plots.BASE, "#7a5cc6"]
    colors = [palette[i % len(palette)] for i in range(ncol)]
    fig = plt.figure(figsize=(4.8 * ncol, 2.1 * n + 3.2), layout="constrained")
    gs = fig.add_gridspec(n + 1, ncol, height_ratios=[2.1] * n + [3.0])

    for col, (title, bs, wv, iv, tv) in enumerate(variants):
        for row, win in enumerate(wins):
            ax = fig.add_subplot(gs[row, col])
            t = win["t"] - win["t"][0]
            ax.plot(t, win["p"].mean(axis=1), color=plots.BLUE, lw=1.0,
                    label="measured (stack mean)")
            ax.plot(t, predict(win, bs, wv, iv, tv).mean(axis=1),
                    color=colors[col % len(colors)], lw=1.0, alpha=0.9,
                    label="predicted")
            kind = "fit" if win["tag"] in fit_tags else "HOLDOUT"
            ax.set_title(f"{title}\n{win['tag']} [{kind}]", loc="left", fontsize=8)
            ax.set_ylabel("W / GPU", fontsize=8)
            ax.tick_params(labelsize=7)
            if row == n - 1:
                ax.legend(fontsize=6.5, loc="upper left", framealpha=0.9)
            if row == n - 1:
                ax.set_xlabel("time in capture (s)", fontsize=8)

    ax = fig.add_subplot(gs[n, 0])
    x = np.arange(len(variants[0][3]))
    width = 0.8 / ncol
    for col, (title, _, _, iv, _tv) in enumerate(variants):
        ax.bar(x + (col - (ncol - 1) / 2) * width, iv, width=width,
               color=colors[col % len(colors)], label=title)
    ax.axhspan(IDLE_FLOOR_W[0], IDLE_FLOOR_W[1], color="0.75", zorder=0,
               label="measured single-GPU idle floor")
    ax.set_xticks(x)
    ax.set_xlabel("GPU", fontsize=8)
    ax.set_ylabel("intercept (W)", fontsize=8)
    ax.set_title("Per-GPU idle intercepts", loc="left", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5)

    if ncol > 1:
        ax = fig.add_subplot(gs[n, 1])
        share = np.mean([w["busy"].mean(axis=(0, 1)) for w in wins], axis=0)
        order = np.argsort(-share)[:10]
        xs = np.arange(len(order))
        for col, (title, _, wv, _, _tv) in enumerate(variants):
            ax.bar(xs + (col - (ncol - 1) / 2) * width, wv[order], width=width,
                   color=colors[col % len(colors)], label=title)
        anchored_names = {a["kernel"] for a in (anchor_report or [])}
        ax.set_xticks(xs)
        ax.set_xticklabels(
            [("* " if labels[i] in anchored_names else "") + labels[i][:26]
             for i in order], rotation=40, ha="right", fontsize=6)
        ax.set_yscale("symlog", linthresh=100)
        ax.set_ylabel("W per unit activity", fontsize=8)
        ax.set_title("Kernel prices (* = anchored at the measured value)",
                     loc="left", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.5)

    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--fit", default="prefill,q90")
    ap.add_argument("--holdout", default="decode")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--basis", default="busy", choices=["busy", "occ"])
    ap.add_argument("--anchor", default=None,
                    help="kernel_prices.json from analyze_kernel_calibration.py; "
                         "fixes the directly measured per-kernel prices")
    ap.add_argument("--pin-idle", type=float, default=None,
                    help="also fit variants with every per-GPU intercept "
                         "pinned at this measured idle floor instead of "
                         "fitted; the control that separates a wrong kernel "
                         "price from an unidentifiable intercept")
    ap.add_argument("--anchor-price", action="append", default=[],
                    metavar="NAME=WATTS",
                    help="fix one kernel name at this price in W per unit busy "
                         "time, repeatable; overrides --anchor for that name "
                         "and adds it to the fitted kernel set. For prices "
                         "measured by a run whose output is not a "
                         "kernel_prices.json, e.g. the nccl_cal all-reduce")
    ap.add_argument("--cap", type=float, default=None,
                    help="upper-bound every FREE per-kernel price at this many "
                         "watts per unit activity; anchored prices and the "
                         "intercepts are left alone. 500 is the documented "
                         "device ceiling for a single saturating kernel "
                         "(the isolated calibration band is 443-495 W). "
                         "Default: no cap, and the solver then puts "
                         "thousands of watts on kernels carrying under a "
                         "hundredth of the busy time")
    ap.add_argument("--temp-slope", type=float, default=None,
                    metavar="W_PER_C",
                    help="add a leakage-vs-die-temperature term at this fixed "
                         "slope, referenced to the per-GPU mean temperature of "
                         "the fit windows. Measured values: 0.44-0.60 W/degC "
                         "at the idle floor (nccl_cal, kernel_cal), 0.94 W/degC "
                         "over heavy2's 37-min fixed-workload prefill span at "
                         "309 W. Off by default")
    ap.add_argument("--fit-temp", action="store_true",
                    help="fit the temperature slope instead of fixing it: one "
                         "extra (T - T_ref) column shared across GPUs, "
                         "constrained non-negative like the kernel prices")
    ap.add_argument("--baseline", default=None, choices=["busy", "occ"],
                    help="also fit an unanchored variant on this basis, over "
                         "the same kernel set, and report it alongside")
    ap.add_argument("--span-settle", type=float, default=0.0,
                    help="drop this many seconds after the start of every "
                         "recorded span of a split burst window; the meter and "
                         "the die both take ~1 s to fall out of a 300 W load, "
                         "which no instantaneous kernel model can follow")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fig", default=None)
    args = ap.parse_args()

    basis = args.basis
    fit_tags = [t for t in args.fit.split(",") if t]
    holdout_tags = [t for t in args.holdout.split(",") if t]
    if args.fit_temp and args.temp_slope is not None:
        ap.error("--fit-temp and --temp-slope are alternatives; pass one")
    use_temp = args.fit_temp or args.temp_slope is not None

    trace = PowerTrace.load(args.run_dir, with_temp=use_temp)
    if use_temp and trace.temp is None:
        ap.error(f"{args.run_dir}/power.csv carries no usable temp_c column")

    bases = {"busy", "occ"}
    names, seen = [], set()
    for tag in fit_tags:
        for b in sorted(bases):
            for k, _ in top_kernels(window_path(args.run_dir, tag), args.top,
                                    occupancy_weight=(b == "occ")):
                if k not in seen:
                    seen.add(k)
                    names.append(k)
    overrides = {}
    for spec in args.anchor_price:
        k, _, v = spec.rpartition("=")
        if not k:
            ap.error(f"--anchor-price expects NAME=WATTS, got {spec!r}")
        overrides[k] = float(v)
    if args.anchor:
        for k in json.loads(Path(args.anchor).read_text())["prices"]:
            if k not in seen:
                seen.add(k)
                names.append(k)
    for k in overrides:
        if k not in seen:
            seen.add(k)
            names.append(k)
    print(f"{len(names)} kernel names: top {args.top} of "
          f"{', '.join(fit_tags)} on the {'/'.join(sorted(bases))} bas"
          f"{'es' if len(bases) > 1 else 'is'}"
          + (", plus every calibrated kernel" if args.anchor else ""))

    wins = [load_window(args.run_dir, t, names, trace, args.cache,
                        args.span_settle)
            for t in fit_tags + holdout_tags]
    for w in wins:
        if w["spans"]:
            print(f"  {w['tag']:<12} {len(w['spans'])} span(s), "
                  f"{len(w['t'])} bins kept, {w['n_bins_dropped']} dropped")
    n_gpu = max(int(d) for win in wins for d in win["devs"]) + 1
    labels = wins[0]["labels"]
    fit_wins = [w for w in wins if w["tag"] in fit_tags]

    anchor_vec = np.full(len(labels), np.nan)
    anchor_report, cal = [], None
    if args.anchor or overrides:
        anchor_vec, anchor_report, cal = resolve_anchors(args.anchor, labels,
                                                         fit_wins, overrides)
        print(f"\nanchored at measured prices ({args.anchor or '--anchor-price'}):")
        for a in anchor_report:
            occ_s = a["serving_mean_occupancy"]
            occ_c = a["calibration_mean_occupancy"]
            where = (f"occupancy cal {occ_c:.3f} vs serving {occ_s:.3f}"
                     if occ_c is not None else
                     f"serving occupancy "
                     + ("n/a" if occ_s is None else f"{occ_s:.3f}"))
            print(f"  {a['kernel'][:44]:<44} {a['price_w_per_busy']:8.1f} W/unit "
                  f"busy  [{a['shape']}, {where}]")
        if cal:
            print(f"  measured idle floor {cal['idle_cold_w']:.1f}-"
                  f"{cal['idle_warm_w']:.1f} W (imposed only in the --pin-idle "
                  f"variants)")

    t_ref = reference_temperature(fit_wins, n_gpu) if use_temp else None
    if use_temp:
        print("\ntemperature term: reference (per-GPU mean over the fit "
              "windows) " + " ".join(f"{v:.1f}" for v in t_ref) + " degC, slope "
              + ("fitted" if args.fit_temp
                 else f"fixed at {args.temp_slope:.3f} W/degC"))

    free_anchor = np.full(len(labels), np.nan)
    plan = []
    if args.baseline:
        plan.append((f"unanchored {args.baseline}-basis, free intercept",
                     args.baseline, free_anchor, None))
    plan.append((("anchored " if (args.anchor or overrides) else "unanchored ") + basis
                 + "-basis, free intercept", basis, anchor_vec, None))
    if args.pin_idle is not None:
        plan.append((("anchored " if (args.anchor or overrides) else "unanchored ") + basis
                     + f"-basis, intercept pinned at {args.pin_idle:.0f} W",
                     basis, anchor_vec, args.pin_idle))
        plan.append((f"unanchored {basis}-basis, intercept pinned at "
                     f"{args.pin_idle:.0f} W", basis, free_anchor,
                     args.pin_idle))

    anchored_names = {a["kernel"] for a in anchor_report}
    results = {"run_dir": args.run_dir, "basis": basis,
               "fit_windows": fit_tags, "holdout_windows": holdout_tags,
               "anchor_source": args.anchor,
               "anchor_price_overrides": overrides, "anchors": anchor_report,
               "cap_w": args.cap,
               "idle_floor_measured_w": list(IDLE_FLOOR_W),
               "variants": {}}
    if use_temp:
        results["temp_term"] = {
            "mode": "fitted" if args.fit_temp else "fixed",
            "slope_requested_w_per_c": args.temp_slope,
            "reference_temp_c": [round(float(v), 2) for v in t_ref],
            "window_mean_temp_c": {
                w["tag"]: round(float(w["temp"].mean()), 2) for w in wins},
            "window_mean_delta_temp_c": {
                w["tag"]: round(float(TempTerm(t_ref, 0.0).delta(w).mean()), 2)
                for w in wins},
        }
    variants = []

    for name, vbasis, vanchor, vpin in plan:
        vtemp = (TempTerm(t_ref, None if args.fit_temp else args.temp_slope)
                 if use_temp else None)
        w, idle, free_ix, n_rows, capped = fit_variant(
            fit_wins, vbasis, labels, n_gpu, vanchor, vpin, args.cap, vtemp)
        variants.append((name, vbasis, w, np.asarray(idle), vtemp))
        entry = {"basis": vbasis, "idle_pinned_w": vpin,
                 "cap_w": args.cap, "capped_kernels": capped,
                 "anchored": sorted(anchored_names) if vanchor is anchor_vec
                             and anchor_report else [],
                 "weights_w": {l: float(v) for l, v in zip(labels, w)},
                 "free_kernels": [labels[i] for i in free_ix],
                 "idle_w": [float(v) for v in idle],
                 "n_rows": n_rows, "windows": {}, "residual_structure": {}}
        if vtemp is not None:
            entry["temp_slope_w_per_c"] = float(vtemp.slope)
            entry["temp_ref_c"] = [float(v) for v in t_ref]

        print(f"\n=== {name} ===")
        print(f"prices (W per unit {vbasis} activity), non-negative, "
              f"{n_rows} rows:")
        for i in np.argsort(-w):
            if w[i] <= 1e-6:
                continue
            share = float(np.mean([win[vbasis][:, :, i].mean() for win in wins]))
            tag = ("anchored" if (labels[i] in anchored_names
                                  and vanchor is anchor_vec)
                   else "capped" if labels[i] in capped else "free")
            print(f"  {w[i]:9.1f}  {tag:<9} {labels[i][:50]:<50} "
                  f"mean act {share:.4f}")
        if capped:
            print(f"  at the {args.cap:.0f} W cap: "
                  f"{', '.join(l[:32] for l in capped)}")
        zero = [labels[i] for i in range(len(labels)) if w[i] <= 1e-6]
        if zero:
            print(f"  driven to zero: {', '.join(l[:32] for l in zero)}")
        print("per-GPU intercepts (W):", " ".join(f"{v:.0f}" for v in idle),
              ("  [pinned]" if vpin is not None else
               f"  [measured single-GPU idle floor {IDLE_FLOOR_W[0]:.0f}-"
               f"{IDLE_FLOOR_W[1]:.0f} W]"))
        if vtemp is not None:
            print(f"temperature slope: {vtemp.slope:+.3f} W/degC "
                  f"[{'fitted' if args.fit_temp else 'fixed'}], reference "
                  + " ".join(f"{v:.1f}" for v in t_ref) + " degC")

        print(f"{'window':<10} {'kind':<8} {'MAE':>7} {'bias':>8} "
              f"{'meas mean':>10} {'energy':>7} {'sd ratio':>9} {'r':>7}")
        for win in wins:
            agg, per_gpu = score(win, vbasis, w, idle, vtemp)
            kind = "fit" if win["tag"] in fit_tags else "HOLDOUT"
            print(f"{win['tag']:<10} {kind:<8} {agg['mean_mae_w']:6.1f}W "
                  f"{agg['mean_bias_w']:+7.1f}W {agg['measured_mean_w']:9.0f}W "
                  f"{agg['mean_energy_ratio']:7.3f} {agg['mean_sd_ratio']:9.2f} "
                  f"{agg['mean_r']:+7.3f}")
            entry["windows"][win["tag"]] = {"kind": kind, **agg,
                                            "per_gpu": per_gpu}
            entry["residual_structure"][win["tag"]] = residual_structure(
                win, vbasis, w, idle, labels, temp=vtemp)
        for tag, rs in entry["residual_structure"].items():
            top = ", ".join(f"{c['kernel'][:24]} {c['r_with_residual']:+.2f}"
                            for c in rs["top_correlates"][:4])
            print(f"  residual {tag:<8} mean {rs['mean_residual_w']:+6.1f} W  "
                  f"sd {rs['sd_residual_w']:5.1f} W  |  {top}")
        results["variants"][name] = entry

    print(f"\n{'variant':<58} {'intercepts':>13} "
          + " ".join(f"{t + ' MAE/energy':>20}" for t in fit_tags + holdout_tags))
    for name, _, _, idle, _tv in variants:
        cells = []
        for t in fit_tags + holdout_tags:
            v = results["variants"][name]["windows"][t]
            cells.append(f"{v['mean_mae_w']:8.1f}W {v['mean_energy_ratio']:8.3f}"
                         .rjust(20))
        print(f"{name[:58]:<58} {min(idle):5.0f}-{max(idle):<5.0f}W "
              + " ".join(cells))

    out = args.out or f"{args.run_dir}/fit_kernel_weights.json"
    Path(out).write_text(json.dumps(results, indent=1))
    print(f"\nwrote {out}")
    if args.fig:
        figure(args.fig, wins, fit_tags, variants, anchor_report)
        print(f"wrote {args.fig}")


if __name__ == "__main__":
    main()
