#!/usr/bin/env python3
"""Is the meter-band per-GPU differential a sampling artefact?

Usage: gpm_meter_alias.py [--run ../artifacts/dsv4pro_gpm] [--cal gpm_cal.json]
                          [--tags q90 prefill decode] [--stagger-ms 2]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vstack.gpumetrics import GpuMetrics  # noqa: E402
from vstack.transient import welch  # noqa: E402
from gpm_model import features_from, predict  # noqa: E402

WINDOWS_S = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]


def band_var(samp: np.ndarray, fs: float) -> float:
    dev = samp - samp.mean(1, keepdims=True)
    vs = []
    for j in range(dev.shape[1]):
        f, ps = welch(dev[:, j], fs, nperseg=256)
        m = f > 0.05
        vs.append(np.trapezoid(ps[m], f[m]))
    return float(np.mean(vs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="../artifacts/dsv4pro_gpm")
    ap.add_argument("--cal", default="../results/power_analysis/nccl_gpm_gpm/gpm_cal.json")
    ap.add_argument("--results", default="../results/power_analysis/dsv4pro_gpm_gpm")
    ap.add_argument("--tags", nargs="+", default=["q90", "prefill", "decode"])
    ap.add_argument("--stagger-ms", type=float, default=2.0)
    ap.add_argument("--meter-hz", type=float, default=20.0)
    a = ap.parse_args()
    run, res_dir = Path(a.run), Path(a.results)
    scale = json.load(open(a.cal))["nvlink_cal"]["scale_gbps_per_pct"]
    out = {"stagger_ms": a.stagger_ms, "windows_s": WINDOWS_S, "tags": {}}
    for tag in a.tags:
        res = json.load(open(res_dir / tag / "gpm_model.json"))
        v = next(x for x in res["variants"] if x["variant"] == res["primary_variant"])
        gm = GpuMetrics.load(next(run.glob(f"gpumetrics_*_{tag}.csv.gz")))
        pf = predict(v, features_from(gm.metrics, gm.uuids, scale), None, 0.0)
        fs, N = gm.fs, pf.shape[1]
        idx0 = np.arange(int(fs * 0.5), len(pf) - int(fs * 0.5), int(round(fs / a.meter_hz)))
        stag = [int(round(a.stagger_ms * 1e-3 * j * fs)) for j in range(N)]
        sim = {}
        for L in WINDOWS_S:
            n = max(1, int(round(L * fs)))
            k = np.ones(n) / n
            sm = np.column_stack([np.convolve(pf[:, j], k, mode="same") for j in range(N)])
            samp = np.column_stack([sm[idx0 + stag[j], j] for j in range(N)])
            sim[L] = band_var(samp, a.meter_hz)
        meas = res["spectra"]["var_meter_band_meas_w2"]
        model_band = res["spectra"]["var_meter_band_model_w2"]
        # the L whose simulated variance is closest to the measured, in log
        best = min(sim, key=lambda L: abs(np.log(sim[L] / meas)))
        out["tags"][tag] = {"measured_w2": meas, "model_in_band_w2": model_band,
                            "stack_mean_sd_w": float(pf.mean(1).std()),
                            "simulated_w2": {str(L): sim[L] for L in WINDOWS_S},
                            "best_window_s": best}
        print(f"{tag}: measured {meas:.0f} W^2, model in band {model_band:.2f} W^2, "
              f"stack-mean sd {pf.mean(1).std():.0f} W; simulated meter: "
              + ", ".join(f"{L*1e3:g} ms -> {sim[L]:.0f}" for L in WINDOWS_S)
              + f"; closest {best*1e3:g} ms")
    json.dump(out, open(res_dir / "meter_alias.json", "w"), indent=1)
    print(f"wrote {res_dir / 'meter_alias.json'}")


if __name__ == "__main__":
    main()
