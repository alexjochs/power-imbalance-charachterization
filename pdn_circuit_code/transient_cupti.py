#!/usr/bin/env python3
"""Balancer and node sizing from the CUPTI kernel-log reconstruction at 0.1 ms.

Usage: transient_cupti.py [--bin-ms 0.1] [--out ../results/power_analysis/transient_cupti]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vstack import transient as tx
from vstack.traces import PowerTrace
import transient_study as ts

WINDOWS = [("dsv4pro_heavy2", "prefill"), ("dsv4pro_heavy3", "decode"),
           ("dsv4pro_gpm", "q90"), ("dsv4pro_tp8", "q90")]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="../results/power_analysis/burst_cal/fit_kernel_weights_capped.json")
    ap.add_argument("--bin-ms", type=float, default=0.1)
    ap.add_argument("--cache", default="../artifacts/cache")
    ap.add_argument("--out", default="../results/power_analysis/transient_cupti")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    prices, idle, meta = tx.load_prices(a.fit)
    res = {"prices": meta, "bin_ms": a.bin_ms, "windows": {}}
    for run, tag in WINDOWS:
        key = f"{run}/{tag}"
        print(key, "...", flush=True)
        rec = tx.reconstruct(f"../artifacts/{run}", tag, prices, idle, a.bin_ms, cache_dir=a.cache)
        p = rec["power"]; dt = a.bin_ms / 1e3
        dev, cm = tx.differential(p)
        k = int(round(1.0 / dt)); cms = np.convolve(cm, np.ones(k) / k, mode="same")
        sl = ts.loaded_stretch(cms)
        dev, cm = dev[sl], cm[sl]
        di = tx.to_current(dev)
        fs = 1.0 / dt
        f, psd = tx.differential_spectrum(dev, fs, nperseg=1 << 16)
        band = {}
        for lo, hi in [(0.1, 1), (1, 10), (10, 100), (100, 1000), (1000, fs / 2)]:
            m = (f >= lo) & (f < hi)
            band[f"{lo:g}-{hi:g} Hz"] = float(np.trapezoid(psd[m], f[m]))
        sized = ts.sizing(di, dt, f"cupti:{key}")
        rating = ts.rating_study(di, dt, f"cupti:{key}", sized)
        # meter in the same window for comparison
        try:
            tr = PowerTrace.load(f"../artifacts/{run}")
            w = tr.window(tag); dm, _ = tx.differential(w.power)
            meter = {"rms": round(float(dm.std()), 2), "p99": round(float(np.percentile(np.abs(dm), 99)), 1),
                     "max": round(float(np.abs(dm).max()), 1), "n": int(len(w.t))}
        except Exception as e:
            meter = f"unavailable: {e}"
        res["windows"][key] = {"sizing": sized, "rating": rating, "band_variance_w2": band,
                               "common_mode_rms_w": float(cm.std()), "common_mode_mean_w": float(cm.mean()),
                               "n_samples": int(len(dev)), "span_s": float(len(dev) * dt),
                               "meter_20hz_differential_w": meter,
                               "reconstructed_per_gpu_mean_w": [float(x) for x in (p[sl]).mean(0)]}
        d = sized["differential_w"]
        tot = max(sum(band.values()), 1e-12)
        print(f"  rms {d['rms']} W p99 {d['p99']} p99.9 {d['p99p9']} max {d['max']}; rating {sized['balancer_rating_w']} W; "
              f"F.Hz(5%) {sized['required_f_bw_times_c_f_hz']['5 % of 0.85 V']}; cm mean {cm.mean():.0f} W rms {cm.std():.0f}")
        print("  band fraction:", {k: round(v / tot, 3) for k, v in band.items()})
        print("  min C 5%:", {k: f"{v*1e6:.0f} uF" for k, v in sized["min_c_at_hardware_bandwidths_f"]["5 % of 0.85 V"].items()})
        print("  rating clip:", {k: v["clip_fraction"] for k, v in rating["by_rating"].items()})
        print("  meter:", meter, flush=True)
    json.dump(res, open(out / "transient_cupti.json", "w"), indent=1)
    print("wrote", out)

if __name__ == "__main__":
    main()
