#!/usr/bin/env python3
"""Test candidate causes of cross-GPU power imbalance against the traces.

Usage: imbalance_causes.py RUN_DIR OUT_DIR [--label L] [--windows a,b,c]
                           [--compare OTHER_RUN_DIR] [--cache DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from vstack.kernels import class_activity_bins, session_epoch_s, CLASS_NAMES
from vstack.traces import PowerTrace

NVML_LAG_S = 0.10
CAL_W = {"nccl": 2645.0, "gemm": 2645.0, "attn": 2645.6, "triton": 2645.0,
         "other": 401.4}


def static_dynamic(trace: PowerTrace, tags):
    """H1: split each window's deviation into persistent and fluctuating parts."""
    out = {}
    for tag in tags:
        w = trace.window(tag)
        if not len(w.t):
            continue
        d = w.deviation()
        static = d.mean(axis=0)                     # (N,) persistent offset
        dyn = d - static[None, :]
        out[tag] = {
            "gpus": w.gpus,
            "static_offset_w": [float(v) for v in static],
            "dynamic_sd_w": [float(v) for v in dyn.std(axis=0)],
            "mean_abs_dev_w": float(np.abs(d).mean()),
            "static_share": float(np.abs(static).sum() /
                                  max(np.abs(d).mean(axis=0).sum(), 1e-9)),
            "p95_spread_w": float(np.percentile(w.spread(), 95)),
            "stack_mean_w": float(w.stack_mean().mean()),
        }
    return out


def activity_spread(run_dir: str, tag: str, trace: PowerTrace, cache_dir=None):
    """H2/H3: cross-GPU spread of per-class activity, in watts."""
    paths = glob.glob(f"{run_dir}/kernels_*_{tag}.csv.gz")
    if not paths:
        return None
    epoch = session_epoch_s(paths[0].replace(".csv.gz", ".meta.json"))
    t_s, act, devs, classes = class_activity_bins(paths[0], bin_ms=50.0)
    t_wall = epoch + NVML_LAG_S + t_s
    p = np.stack([trace.power[:, trace.gpus.index(d)] for d in devs], axis=1) \
        if all(d in trace.gpus for d in devs) else None
    p = np.stack([np.interp(t_wall, trace.t, trace.power[:, trace.gpus.index(d)])
                  for d in devs], axis=1)

    w_vec = np.array([CAL_W[c] for c in classes])
    act_w = act * w_vec[None, None, :]              # (bins, gpu, class) watts
    dev_act = act_w - act_w.mean(axis=1, keepdims=True)
    dev_p = p - p.mean(axis=1, keepdims=True)

    per_class = {}
    for i, c in enumerate(classes):
        a = dev_act[:, :, i]
        rr = (float(np.corrcoef(a.ravel(), dev_p.ravel())[0, 1])
              if a.std() > 0 else None)
        per_class[c] = {
            "mean_activity_w": float(act_w[:, :, i].mean()),
            "cross_gpu_dev_sd_w": float(a.std()),
            "r_with_power_dev": None if rr is None else round(rr, 3),
        }
    total_dev = dev_act.sum(axis=2)
    return {
        "n_bins": int(act.shape[0]),
        "devs": devs,
        "measured_power_dev_sd_w": float(dev_p.std()),
        "activity_dev_sd_w": float(total_dev.std()),
        "explained_sd_ratio": float(total_dev.std() / max(dev_p.std(), 1e-9)),
        "r_total": round(float(np.corrcoef(total_dev.ravel(),
                                           dev_p.ravel())[0, 1]), 3),
        "per_class": per_class,
        "per_gpu_activity_mean_w": {d: float(act_w[:, g, :].sum(axis=1).mean())
                                    for g, d in enumerate(devs)},
    }


def _safe_r(a, b):
    """Pearson r, or None when a series is constant (e.g. locked clocks)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def clocks_and_temps(run_dir: str, trace: PowerTrace, tags):
    """H4: per-GPU clock and temperature divergence, and their link to power."""
    df = pd.read_csv(Path(run_dir) / "power.csv")
    out = {}
    for tag in tags:
        if tag not in trace.windows:
            continue
        t0, t1 = trace.windows[tag]
        d = df[(df.t_wall >= t0) & (df.t_wall <= t1)]
        if d.empty:
            continue
        g = d.groupby("gpu")
        sm = g["sm_mhz"].mean()
        tp = g["temp_c"].mean()
        pw = g["power_w_inst"].mean() if d["power_w_inst"].notna().any() \
            else g["power_w"].mean()
        out[tag] = {
            "sm_mhz_mean": {str(k): float(v) for k, v in sm.items()},
            "sm_mhz_spread": float(sm.max() - sm.min()),
            "temp_c_mean": {str(k): float(v) for k, v in tp.items()},
            "temp_c_spread": float(tp.max() - tp.min()),
            "r_temp_vs_power": _safe_r(tp.values, pw.values),
            "r_clock_vs_power": _safe_r(sm.values, pw.values),
        }
    return out


def compare_static(a: dict, b: dict, label_a: str, label_b: str):
    """Do the persistent offsets survive a change of model?"""
    out = {}
    for tag_a, va in a.items():
        for tag_b, vb in b.items():
            gs = [g for g in va["gpus"] if g in vb["gpus"]]
            if len(gs) < 3:
                continue
            xa = np.array([va["static_offset_w"][va["gpus"].index(g)] for g in gs])
            xb = np.array([vb["static_offset_w"][vb["gpus"].index(g)] for g in gs])
            if xa.std() == 0 or xb.std() == 0:
                continue
            out[f"{label_a}:{tag_a} vs {label_b}:{tag_b}"] = {
                "gpus": gs,
                "r": round(float(np.corrcoef(xa, xb)[0, 1]), 3),
                "offsets_a_w": [round(float(v), 1) for v in xa],
                "offsets_b_w": [round(float(v), 1) for v in xb],
            }
    return out


def figure(out_path, label, sd, spread, clocks, cross, tags, headline,
           label_a="model A", label_b="model B"):
    import matplotlib.pyplot as plt
    from vstack import plots

    have_cross = bool(cross)
    n = 4 if have_cross else 3
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.1), layout="constrained")

    # H1: persistent vs fluctuating, per GPU
    ax = axes[0]
    tag = headline
    v = sd[tag]
    x = np.arange(len(v["gpus"]))
    ax.bar(x - 0.2, v["static_offset_w"], 0.4, color=plots.BLUE,
           label="persistent offset")
    ax.bar(x + 0.2, v["dynamic_sd_w"], 0.4, color=plots.ORANGE,
           label="fluctuation (sd)")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(v["gpus"])
    ax.set_xlabel("GPU"); ax.set_ylabel("W")
    ax.set_title(f"H1 {tag}: {100*v['static_share']:.0f} % of mean |dev|\n"
                 f"is a persistent offset", loc="left", fontsize=8)
    ax.legend(fontsize=6.5)

    # H2/H3: how much of the power spread the kernel log explains
    ax = axes[1]
    names, meas, expl = [], [], []
    for t in tags:
        if spread.get(t):
            names.append(t)
            meas.append(spread[t]["measured_power_dev_sd_w"])
            expl.append(spread[t]["activity_dev_sd_w"])
    x = np.arange(len(names))
    ax.bar(x - 0.2, meas, 0.4, color=plots.BLUE, label="measured power dev")
    ax.bar(x + 0.2, expl, 0.4, color=plots.ORANGE, label="predicted from\nkernel activity")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=7)
    ax.set_ylabel("cross-GPU deviation, sd (W)")
    ax.set_title("H2/H3: divergent kernel work\nexplains little of the spread",
                 loc="left", fontsize=8)
    ax.legend(fontsize=6.5)

    # H4: clocks and temperature
    ax = axes[2]
    t = headline
    if t in clocks:
        c = clocks[t]
        gs = sorted(c["sm_mhz_mean"], key=int)
        ax.plot(gs, [c["sm_mhz_mean"][g] for g in gs], "o-", color=plots.BLUE,
                label=f"SM clock (spread {c['sm_mhz_spread']:.1f} MHz)")
        ax.set_ylabel("MHz", color=plots.BLUE)
        ax.set_xlabel("GPU")
        ax2 = ax.twinx()
        ax2.plot(gs, [c["temp_c_mean"][g] for g in gs], "s--", color=plots.ORANGE,
                 label=f"temp (spread {c['temp_c_spread']:.1f} C)")
        ax2.set_ylabel("degC", color=plots.ORANGE)
        ax.set_title("H4: clocks flat, temps vary", loc="left", fontsize=8)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="lower left")

    # cross-model persistence of the static offsets
    if have_cross:
        ax = axes[3]
        pref = [k for k in sorted(cross) if k.startswith(f"{label_a}:{headline} ")]
        key = pref[0] if pref else sorted(cross)[0]
        c = cross[key]
        name_a, name_b = key.split(" vs ")
        ax.scatter(c["offsets_a_w"], c["offsets_b_w"], color=plots.BLUE, zorder=3)
        for g, xa, xb in zip(c["gpus"], c["offsets_a_w"], c["offsets_b_w"]):
            ax.annotate(g, (xa, xb), fontsize=6, xytext=(3, 3),
                        textcoords="offset points")
        ax.axhline(0, color="0.7", lw=0.8); ax.axvline(0, color="0.7", lw=0.8)
        ax.set_xlabel(f"offset, {name_a} (W)", fontsize=8)
        ax.set_ylabel(f"offset, {name_b} (W)", fontsize=8)
        ax.set_title(f"Device vs workload: offsets persist\n"
                     f"only partly across models, r = {c['r']:+.2f}",
                     loc="left", fontsize=8)

    fig.suptitle(f"{label}: candidate causes of cross-GPU power imbalance",
                 fontsize=10, x=0.01, ha="left")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--label", default=None)
    ap.add_argument("--windows", default=None)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--compare-label", default="other")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--headline-window", default=None,
                    help="window used for the per-GPU panels (default: last)")
    ap.add_argument("--no-kernels", action="store_true",
                    help="skip H2/H3 (kernel logs are large and slow to stream)")
    args = ap.parse_args()

    run = Path(args.run_dir)
    label = args.label or run.name
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    trace = PowerTrace.load(run)
    tags = args.windows.split(",") if args.windows else sorted(trace.windows)
    tags = [t for t in tags if t in trace.windows and len(trace.window(t).t)]

    sd = static_dynamic(trace, tags)
    print(f"H1  persistent vs fluctuating deviation ({label})")
    for t in tags:
        v = sd[t]
        print(f"  {t:<9} mean |dev| {v['mean_abs_dev_w']:5.1f} W   "
              f"persistent share {100*v['static_share']:4.0f} %   "
              f"offsets " + " ".join(f"{g}:{o:+.0f}" for g, o in
                                     zip(v["gpus"], v["static_offset_w"])))

    print(f"\nH2/H3  does divergent kernel work explain the spread?"
          + ("  [skipped: --no-kernels]" if args.no_kernels else ""))
    spread = {}
    for t in ([] if args.no_kernels else tags):
        s = activity_spread(str(run), t, trace, args.cache)
        spread[t] = s
        if not s:
            print(f"  {t:<9} no kernel log")
            continue
        print(f"  {t:<9} measured power dev sd {s['measured_power_dev_sd_w']:5.1f} W  "
              f"vs activity-predicted {s['activity_dev_sd_w']:5.1f} W  "
              f"({100*s['explained_sd_ratio']:.0f} %)   r={s['r_total']:+.3f}")
        for c in CLASS_NAMES:
            pc = s["per_class"][c]
            if pc["mean_activity_w"] < 1.0:
                continue
            print(f"      {c:<7} mean {pc['mean_activity_w']:6.1f} W  "
                  f"cross-GPU dev sd {pc['cross_gpu_dev_sd_w']:5.2f} W  "
                  f"r with power dev {pc['r_with_power_dev']}")

    clocks = clocks_and_temps(str(run), trace, tags)
    print(f"\nH4  clock / thermal divergence")
    for t in tags:
        if t not in clocks:
            continue
        c = clocks[t]
        rc = c["r_clock_vs_power"]
        rt = c["r_temp_vs_power"]
        print(f"  {t:<9} SM clock spread {c['sm_mhz_spread']:5.1f} MHz "
              f"(r with power {'flat' if rc is None else f'{rc:+.2f}'})   "
              f"temp spread {c['temp_c_spread']:4.1f} C "
              f"(r with power {'n/a' if rt is None else f'{rt:+.2f}'})")

    cross = {}
    if args.compare:
        other = PowerTrace.load(args.compare)
        otags = [t for t in sorted(other.windows) if len(other.window(t).t)]
        sd_other = static_dynamic(other, otags)
        cross = compare_static(sd, sd_other, label, args.compare_label)
        print(f"\nDevice vs workload: persistence of the offsets across models")
        for k, v in sorted(cross.items()):
            print(f"  {k:<44} r = {v['r']:+.2f}")

    res = {"label": label, "windows": tags, "h1_static_dynamic": sd,
           "h2_h3_activity_spread": spread, "h4_clocks_temps": clocks,
           "cross_model_static": cross}
    (out / "imbalance_causes.json").write_text(json.dumps(res, indent=1))
    headline = args.headline_window if args.headline_window in sd else tags[-1]
    figure(out / "imbalance_causes.png", label, sd, spread, clocks, cross, tags,
           headline, label, args.compare_label)
    print(f"\nwrote {out}/imbalance_causes.json and imbalance_causes.png")


if __name__ == "__main__":
    main()
