#!/usr/bin/env python3
"""Counter-based per-GPU power model from nsys GPU-metrics samples.

Usage:
    gpm_model.py RUN_DIR --tag TAG --cal gpm_cal.json [--out OUT_DIR]
                 [--temp-slope 0.90] [--holdout-frac 0.3] [--bin-s 0.05]
                 [--fs-out 1000]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vstack.gpumetrics import GpuMetrics  # noqa: E402
from vstack.kernels import nnls  # noqa: E402
from vstack import nvlink_cal  # noqa: E402

FEATURES = ["sms_active", "sm_issue", "tensor_active", "dram_rw", "nvlink_tx_gbps",
            "nvlink_rx_gbps", "pcie_rxtx"]


def features_from(metrics: dict[str, np.ndarray], uuids: list[str] | None = None,
                  scale: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    m = {k: np.nan_to_num(v) for k, v in metrics.items()}
    nv = lambda d: sum(m[f"nvlink_{d}_{r}_user_data"] for r in ("requests", "responses"))
    conv = (lambda x: nvlink_cal.apply_scale(x, uuids, scale)) if (uuids and scale) else (lambda x: x)
    return {"sms_active": m["sms_active"], "sm_issue": m["sm_issue"],
            "tensor_active": m["tensor_active"],
            "dram_rw": m["dram_read_bandwidth"] + m["dram_write_bandwidth"],
            "nvlink_tx_gbps": conv(nv("tx")), "nvlink_rx_gbps": conv(nv("rx")),
            "pcie_rxtx": m["pcie_rx_throughput"] + m["pcie_tx_throughput"]}


def stats(meas: np.ndarray, pred: np.ndarray) -> dict:
    """Total (stack mean) and differential (deviation from stack mean)."""
    tot_m, tot_p = meas.mean(1), pred.mean(1)
    dif_m, dif_p = meas - meas.mean(1, keepdims=True), pred - pred.mean(1, keepdims=True)
    def r(a, b):
        a, b = a.reshape(-1), b.reshape(-1)
        return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    om, op = dif_m.mean(0), dif_p.mean(0)
    return {"total_mae_w": float(np.mean(np.abs(tot_m - tot_p))),
            "total_r": r(tot_m, tot_p),
            "total_bias_w": float(np.mean(tot_p - tot_m)),
            "diff_mae_w": float(np.mean(np.abs(dif_m - dif_p))),
            "diff_r": r(dif_m, dif_p),
            "diff_rms_meas_w": float(np.sqrt(np.mean(dif_m ** 2))),
            "diff_rms_pred_w": float(np.sqrt(np.mean(dif_p ** 2))),
            "offset_r": r(om, op),
            "offset_rms_resid_w": float(np.sqrt(np.mean((om - op) ** 2))),
            "offset_spread_meas_w": float(om.max() - om.min()),
            "offset_spread_pred_w": float(op.max() - op.min()),
            "offset_meas_w": om.round(2).tolist(),
            "offset_pred_w": op.round(2).tolist()}


def fit_variant(name: str, feats: dict[str, np.ndarray], meas: np.ndarray,
                temp: np.ndarray | None, t_slope: float, n_fit: int,
                anchored: dict[str, float] | None = None,
                floors: np.ndarray | None = None) -> dict:
    T, N = meas.shape
    t_ref = float(np.nanmean(temp)) if temp is not None else 0.0
    fixed = np.zeros((T, N))
    if temp is not None:
        fixed += t_slope * (temp - t_ref)
    anchored = anchored or {}
    for f, w in anchored.items():
        fixed += w * feats[f]
    if floors is not None:
        fixed += floors[None, :]
    free = [f for f in FEATURES if f not in anchored]
    cols = [feats[f].reshape(-1) for f in free]
    if floors is None:
        for g in range(N):
            e = np.zeros((T, N)); e[:, g] = 1.0
            cols.append(e.reshape(-1))
    A = np.column_stack(cols)
    y = (meas - fixed).reshape(-1)
    rows = np.arange(T * N) < n_fit * N
    coef = nnls(A[rows], y[rows])
    pred = (A @ coef).reshape(T, N) + fixed
    prices = dict(anchored)
    prices.update(zip(free, map(float, coef[:len(free)])))
    intercepts = floors.tolist() if floors is not None else list(map(float, coef[len(free):]))
    return {"variant": name, "prices": {f: prices[f] for f in FEATURES},
            "anchored": sorted(anchored), "intercepts_fitted": floors is None,
            "intercepts_w": [float(v) for v in intercepts], "t_ref_c": t_ref,
            "fit": stats(meas[:n_fit], pred[:n_fit]),
            "holdout": stats(meas[n_fit:], pred[n_fit:]) if n_fit < T else None,
            "_pred": pred, "_coef": coef, "_free": free, "_fixed_static": floors}


def predict(v: dict, feats: dict[str, np.ndarray], temp: np.ndarray | None,
            t_slope: float) -> np.ndarray:
    """Evaluate a fitted variant on new (T', N) features."""
    T, N = next(iter(feats.values())).shape
    out = np.zeros((T, N))
    if temp is not None:
        out += t_slope * (temp - v["t_ref_c"])
    for f in FEATURES:
        out += v["prices"][f] * feats[f]
    out += np.array(v["intercepts_w"])[None, :]
    return out


def welch_diff(dev: np.ndarray, fs: float):
    """Mean over GPUs of the per-GPU differential PSD (Welch, Hann)."""
    from vstack.transient import welch
    n = dev.shape[0]
    nper = int(min(n, max(256, 2 ** int(np.log2(max(n // 8, 256))))))
    psds = []
    for j in range(dev.shape[1]):
        f, p = welch(dev[:, j], fs, nperseg=nper)
        psds.append(p)
    return f, np.mean(psds, axis=0)


def fmt(d: dict) -> dict:
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()
            if not k.startswith("offset_") or k in ("offset_r", "offset_rms_resid_w")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cal", default=None,
                    help="gpm_cal.json from analyze_gpm_cal.py: NVLink scale, "
                         "differential NVLink price and per-GPU idle floors")
    ap.add_argument("--temp-slope", type=float, default=0.90)
    ap.add_argument("--holdout-frac", type=float, default=0.3)
    ap.add_argument("--bin-s", type=float, default=0.05)
    ap.add_argument("--fs-out", type=float, default=1000.0,
                    help="rate of the reconstructed waveform (<= sample rate)")
    ap.add_argument("--no-temp", action="store_true")
    ap.add_argument("--prices-json", default=None,
                    help="gpm_model.json of another window: take its anchored "
                         "compute prices, fit only the intercepts here ('transfer' "
                         "variant, made primary). A flat window has no leverage on "
                         "the prices that set fast amplitude; q90 has.")
    ap.add_argument("--lag-s", type=float, default=None,
                    help="meter latency: counters are averaged over the bin ending "
                         "lag_s before each meter stamp; default = scan 0..0.2 s on "
                         "the stack mean and take the best")
    a = ap.parse_args()
    run = Path(a.run_dir)
    csvs = sorted(run.glob(f"gpumetrics_*_{a.tag}.csv.gz")) or sorted(run.glob(f"gpumetrics_*{a.tag}*.csv.gz"))
    csvs = [c for c in csvs if "metricsonly" not in c.name] or csvs
    if not csvs:
        sys.exit(f"no gpumetrics csv for tag {a.tag} in {run}")
    out = Path(a.out) if a.out else Path("../results/power_analysis") / f"{run.name}_gpm" / a.tag
    out.mkdir(parents=True, exist_ok=True)

    gm = GpuMetrics.load(csvs[0])
    t0, t1 = gm.t[0] + 1.0, gm.t[-1] - 0.5
    print(f"{csvs[0].name}: fs={gm.fs:.0f} Hz, {t1-t0:.1f} s, {len(gm.gpus)} GPUs")

    p = pd.read_csv(run / "power.csv")
    col = "power_w_inst" if p["power_w_inst"].notna().mean() > 0.99 else "power_w"
    p = p[(p.t_wall >= t0) & (p.t_wall < t1)]
    pw = p.pivot_table(index="t_wall", columns="uuid", values=col).dropna()
    tw = p.pivot_table(index="t_wall", columns="uuid", values="temp_c").reindex(pw.index)
    missing = [u for u in gm.uuids if u not in pw.columns]
    if missing:
        sys.exit(f"power.csv lacks GPUs {missing}")
    meas = pw[gm.uuids].to_numpy(float)
    temp = None if a.no_temp else tw[gm.uuids].to_numpy(float)
    t_meter = pw.index.to_numpy(float)
    n_gpu = len(gm.gpus)

    cal = json.load(open(a.cal)) if a.cal else None
    nvl_scale = None
    anchor = None
    floors = None
    if cal:
        nvl_scale = cal["nvlink_cal"]["scale_gbps_per_pct"]
        miss = [u for u in gm.uuids if u not in nvl_scale]
        if miss:
            print(f"WARNING: no NVLink scale for {len(miss)} GPU(s): {miss}")
        dp = cal["differential_price_by_direction"]["pooled"]
        anchor = {"nvlink_tx_gbps": float(dp["tx_w_per_gbps_mean"]),
                  "nvlink_rx_gbps": float(dp["rx_w_per_gbps_mean"]), "pcie_rxtx": 0.0}
        print(f"anchor: NVLink TX {anchor['nvlink_tx_gbps']:.3f} +- {dp['tx_w_per_gbps_sd']:.3f}, "
              f"RX {anchor['nvlink_rx_gbps']:.3f} +- {dp['rx_w_per_gbps_sd']:.3f} W per GB/s "
              f"(relative to PCIe relay; PCIe carries no separate price)")
        fl = cal.get("idle_floor_by_uuid", {})
        if all(u in fl for u in gm.uuids):
            floors = np.zeros(n_gpu)
        else:
            print("WARNING: calibration lacks idle floors for these UUIDs; strict variant skipped")
    else:
        print("WARNING: --cal not given; NVLink percent used unscaled and is NOT "
              "comparable across GPUs on this node; only the free variant runs")

    if a.lag_s is None:
        tot = meas.mean(1)
        sm = gm.bin(0.01)
        act = np.nanmean(sm.metrics["sms_active"], 1)
        best = (0.0, -1.0)
        for lag in np.arange(0.0, 0.201, 0.01):
            al_ = sm.align_to(t_meter - lag - a.bin_s / 2, a.bin_s)["sms_active"]
            x = np.nanmean(al_, 1)
            ok_ = ~np.isnan(x)
            r = np.corrcoef(x[ok_], tot[ok_])[0, 1] if ok_.sum() > 10 and x[ok_].std() > 0 else -1
            if r > best[1]:
                best = (float(lag), float(r))
        a.lag_s = best[0]
        print(f"meter lag scan: best {a.lag_s:.2f} s (r={best[1]:.3f} on stack mean vs SMs active)")
    al = gm.align_to(t_meter - a.lag_s - a.bin_s / 2, a.bin_s)
    feats = features_from(al, gm.uuids, nvl_scale)
    ok = ~np.isnan(feats["sms_active"]).any(1)
    meas, feats = meas[ok], {k: v[ok] for k, v in feats.items()}
    temp = temp[ok] if temp is not None else None
    t_meter = t_meter[ok]
    T = len(t_meter)
    n_fit = int(T * (1 - a.holdout_frac))
    if floors is not None:
        t_ref = float(np.nanmean(temp)) if temp is not None else 0.0
        tg = np.nanmean(temp, 0) if temp is not None else np.full(n_gpu, t_ref)
        floors = np.array([fl[u]["intercept_w"] + fl[u]["w_per_c"] * tg[j]
                           for j, u in enumerate(gm.uuids)])
        floors = floors - a.temp_slope * (tg - t_ref)

    variants = [fit_variant("free", feats, meas, temp, a.temp_slope, n_fit)]
    if anchor:
        variants.append(fit_variant("anchored", feats, meas, temp, a.temp_slope, n_fit, anchor))
        if floors is not None:
            variants.append(fit_variant("strict", feats, meas, temp, a.temp_slope, n_fit, anchor, floors))
    for v in variants:
        print(f"\n[{v['variant']}] prices W per unit (nvlink_*_gbps in W per GB/s):",
              {k: round(x, 3) for k, x in v["prices"].items()})
        print("  intercepts W" + (" (fitted)" if v["intercepts_fitted"] else " (measured idle floors)") + ":",
              np.round(v["intercepts_w"], 1).tolist())
        print("  fit    :", fmt(v["fit"]))
        if v["holdout"]:
            print("  holdout:", fmt(v["holdout"]))
        print("  offsets meas:", v["fit"]["offset_meas_w"])
        print("          pred:", v["fit"]["offset_pred_w"])

    if a.prices_json:
        src = json.load(open(a.prices_json))
        sv = next(v for v in src["variants"] if v["variant"] == "anchored")
        fixed_prices = {f: float(sv["prices"][f]) for f in FEATURES}
        variants.append(fit_variant("transfer", feats, meas, temp, a.temp_slope, n_fit, fixed_prices))
        v = variants[-1]
        print(f"\n[transfer] prices from {a.prices_json}:", {k: round(x, 3) for k, x in v["prices"].items()})
        print("  intercepts W (fitted):", np.round(v["intercepts_w"], 1).tolist())
        print("  fit    :", fmt(v["fit"]))
        if v["holdout"]:
            print("  holdout:", fmt(v["holdout"]))
    primary = next((v for v in variants if v["variant"] == ("transfer" if a.prices_json else "anchored")), variants[0])
    pred = primary["_pred"]

    # --- full-rate reconstruction and spectra (primary variant)
    dec = max(1, int(round(gm.fs / a.fs_out)))
    gm_w = gm.window(t0, t1)
    gm_w = gm_w.bin(dec / gm.fs) if dec > 1 else gm_w
    ff = features_from(gm_w.metrics, gm_w.uuids, nvl_scale)
    if temp is not None:
        ti = np.clip(np.searchsorted(t_meter, gm_w.t) - 1, 0, T - 1)
        temp_f = temp[ti]
    else:
        temp_f = None
    pf = predict(primary, ff, temp_f, a.temp_slope)
    dev_f = pf - pf.mean(1, keepdims=True)
    dev_m = meas - meas.mean(1, keepdims=True)
    fs_meter = 1.0 / np.median(np.diff(t_meter))
    f_m, psd_m = welch_diff(dev_m, fs_meter)
    f_f, psd_f = welch_diff(dev_f, gm_w.fs)
    band = (f_f > 0.05) & (f_f < fs_meter / 2)
    band_m = (f_m > 0.05)
    var_meter_band_meas = float(np.trapezoid(psd_m[band_m], f_m[band_m]))
    var_meter_band_pred = float(np.trapezoid(psd_f[band], f_f[band]))
    var_above = float(np.trapezoid(psd_f[f_f >= fs_meter / 2], f_f[f_f >= fs_meter / 2]))
    print(f"\n[{primary['variant']}] differential variance in meter band: measured {var_meter_band_meas:.2f} W^2, "
          f"model {var_meter_band_pred:.2f} W^2; model above meter band {var_above:.2f} W^2")
    peak_diff = float(np.abs(dev_f).max())
    p99_diff = float(np.percentile(np.abs(dev_f), 99))
    print(f"full-rate |differential| p99 {p99_diff:.1f} W, peak {peak_diff:.1f} W "
          f"(meter band: p99 {np.percentile(np.abs(dev_m), 99):.1f}, peak {np.abs(dev_m).max():.1f})")

    np.savez_compressed(out / "reconstruction.npz", t=gm_w.t, power=pf.astype(np.float32),
                        uuids=np.array(gm_w.uuids), f_model=f_f, psd_model=psd_f,
                        f_meter=f_m, psd_meter=psd_m)
    res = {"run": str(run), "tag": a.tag, "source": csvs[0].name, "fs_hz": gm.fs,
           "fs_out_hz": gm_w.fs, "meter_fs_hz": fs_meter, "power_column": col,
           "calibration": a.cal, "anchor": anchor, "prices_json": a.prices_json,
           "temp_slope_w_per_c": 0.0 if a.no_temp else a.temp_slope,
           "meter_lag_s": a.lag_s, "bin_s": a.bin_s,
           "n_meter_samples": int(T), "n_fit": int(n_fit), "uuids": gm.uuids,
           "primary_variant": primary["variant"],
           "variants": [{k: v for k, v in x.items() if not k.startswith("_")} for x in variants],
           "spectra": {"var_meter_band_meas_w2": var_meter_band_meas,
                       "var_meter_band_model_w2": var_meter_band_pred,
                       "var_model_above_meter_w2": var_above,
                       "p99_abs_diff_full_w": p99_diff, "peak_abs_diff_full_w": peak_diff,
                       "p99_abs_diff_meter_w": float(np.percentile(np.abs(dev_m), 99)),
                       "peak_abs_diff_meter_w": float(np.abs(dev_m).max())}}
    json.dump(res, open(out / "gpm_model.json", "w"), indent=1)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, figsize=(9, 9))
        tt = t_meter - t_meter[0]
        ax[0].plot(tt, meas.mean(1), "k", lw=0.8, label="measured stack mean")
        ax[0].plot(tt, pred.mean(1), "C1", lw=0.8, label=f"model ({primary['variant']})")
        ax[0].axvline(tt[n_fit - 1], color="gray", ls="--", lw=0.7)
        ax[0].set_ylabel("W"); ax[0].legend(fontsize=8); ax[0].set_title(f"{run.name} {a.tag}: total")
        for j in range(n_gpu):
            ax[1].plot(tt, dev_m[:, j], lw=0.6, color=f"C{j}", alpha=0.7)
            ax[1].plot(tt, (pred - pred.mean(1, keepdims=True))[:, j], lw=0.6, color=f"C{j}", ls="--")
        ax[1].set_ylabel("W from stack mean"); ax[1].set_title("differential: measured (solid) vs model (dashed)")
        ax[2].loglog(f_m[1:], psd_m[1:], "k", lw=0.8, label="meter")
        ax[2].loglog(f_f[1:], psd_f[1:], "C1", lw=0.8, label=f"model @ {gm_w.fs:.0f} Hz")
        ax[2].set_xlabel("Hz"); ax[2].set_ylabel("W$^2$/Hz"); ax[2].legend(fontsize=8)
        ax[2].set_title("differential PSD")
        fig.tight_layout(); fig.savefig(out / "gpm_model.png", dpi=130)
    except Exception as e:  # plotting is optional
        print("plot skipped:", e)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
