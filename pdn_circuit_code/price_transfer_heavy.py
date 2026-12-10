#!/usr/bin/env python3
"""Does the burst-fitted kernel price list transfer to the heavy-load capture?

Usage: price_transfer_heavy.py [--fit ../results/power_analysis/burst_cal/fit_kernel_weights.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import fit_kernel_weights as fkw
from vstack.traces import PowerTrace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="../results/power_analysis/burst_cal/fit_kernel_weights.json")
    ap.add_argument("--variant", default="anchored busy-basis, free intercept")
    ap.add_argument("--run", default="../artifacts/dsv4pro_heavy")
    ap.add_argument("--tags", default="q150")
    ap.add_argument("--basis", default="busy")
    ap.add_argument("--cache", default="../artifacts/cache")
    ap.add_argument("--out", default="../results/power_analysis/dsv4pro_heavy/price_transfer.json")
    args = ap.parse_args()

    fit = json.loads(Path(args.fit).read_text())
    var = fit["variants"][args.variant]
    weights = var["weights_w"]
    labels = list(weights.keys())            # kernel set + "rest", in fit order
    names = [k for k in labels if k != "rest"]
    w_vec = np.array([weights[k] for k in labels], float)
    idle = list(var["idle_w"])

    trace = PowerTrace.load(args.run)
    res = {
        "source_fit": args.fit,
        "variant": args.variant,
        "basis": args.basis,
        "fit_windows": fit["fit_windows"],
        "fit_window_measured_mean_w": {
            t: round(v["measured_mean_w"], 1)
            for t, v in var["windows"].items()},
        "fit_window_power_range_w": [
            round(min(v["measured_mean_w"] for v in var["windows"].values()), 1),
            round(max(v["measured_mean_w"] for v in var["windows"].values()), 1)],
        "transfer": {},
        "refit": {},
    }

    Path(args.cache).mkdir(parents=True, exist_ok=True)
    for tag in args.tags.split(","):
        win = fkw.load_window(args.run, tag, names, trace, args.cache)
        agg, per_gpu = fkw.score(win, args.basis, w_vec, idle)
        pred = fkw.predict(win, args.basis, w_vec, idle)
        res["transfer"][tag] = {
            "n_bins": int(win[args.basis].shape[0]),
            "measured_mean_w": round(float(win["p"].mean()), 1),
            "predicted_mean_w": round(float(pred.mean()), 1),
            "measured_p99_w": round(float(np.percentile(win["p"], 99)), 1),
            "measured_max_w": round(float(win["p"].max()), 1),
            "agg": {k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in agg.items()},
            "per_gpu": per_gpu,
            "residual_structure": fkw.residual_structure(
                win, args.basis, w_vec, idle, win["labels"]),
        }

        anchor_names = set(var["anchored"])
        anchor_vec = np.array([weights[k] if k in anchor_names else np.nan
                               for k in win["labels"]], float)
        free_ix = [i for i, k in enumerate(win["labels"]) if k not in anchor_names]
        n_gpu = len(trace.gpus)
        X, y = fkw.design(win, args.basis, n_gpu, free_ix, anchor_vec)
        coef = fkw.nnls_capped(X, y, 500.0, len(free_ix))[0]
        w_re = np.nan_to_num(anchor_vec)
        for j, i in enumerate(free_ix):
            w_re[i] = coef[j]
        idle_re = list(coef[len(free_ix):])
        agg_re, per_gpu_re = fkw.score(win, args.basis, w_re, idle_re)
        res["refit"][tag] = {
            "agg": {k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in agg_re.items()},
            "idle_w": [round(float(v), 1) for v in idle_re],
            "idle_w_from_burst_fit": [round(float(v), 1) for v in idle],
            "weights_w": {k: round(float(v), 1)
                          for k, v in zip(win["labels"], w_re) if v > 0},
            "weights_w_from_burst_fit": {k: round(float(v), 1)
                                         for k, v in weights.items() if v > 0},
        }

        t = res["transfer"][tag]
        print(f"\n{tag}: {t['n_bins']} bins, measured {t['measured_mean_w']} W/GPU "
              f"(p99 {t['measured_p99_w']}, max {t['measured_max_w']})")
        print(f"  burst prices, applied unchanged: MAE {agg['mean_mae_w']:.1f} W, "
              f"bias {agg['mean_bias_w']:+.1f} W, energy ratio "
              f"{agg['mean_energy_ratio']:.3f}, sd ratio {agg['mean_sd_ratio']:.2f}, "
              f"r {agg['mean_r']:.3f}")
        print(f"  refit on this window:            MAE {agg_re['mean_mae_w']:.1f} W, "
              f"bias {agg_re['mean_bias_w']:+.1f} W, energy ratio "
              f"{agg_re['mean_energy_ratio']:.3f}, sd ratio {agg_re['mean_sd_ratio']:.2f}, "
              f"r {agg_re['mean_r']:.3f}")
        print(f"  intercepts burst -> heavy: "
              + " ".join(f"{a:.0f}->{b:.0f}" for a, b in zip(idle, idle_re)))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
