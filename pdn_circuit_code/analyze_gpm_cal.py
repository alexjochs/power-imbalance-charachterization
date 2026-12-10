#!/usr/bin/env python3
"""Per-GPU hardware counters against per-GPU power on the NCCL calibration.

Usage: analyze_gpm_cal.py RUN_DIR [--label L] [--out OUT_DIR] [--bin-s 0.05]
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

SETTLE_S = 4.0
TAIL_S = 0.5
FEATURES = ["sms_active", "sm_issue", "tensor_active", "dram_rw", "nvlink_gbps", "pcie_rxtx"]
REPORT_ONLY = ["nvlink_user", "nvlink_proto", "nvlink_tx_user", "nvlink_rx_user"]


HBM_GBPS_PER_PCT = 4814.0 / 100.0
PCIE_GBPS_PER_PCT = 0.57


def derived(gm: GpuMetrics) -> dict[str, np.ndarray]:
    m = {k: np.nan_to_num(v) for k, v in gm.metrics.items()}
    nv = lambda d, kind: sum(m[f"nvlink_{d}_{r}_{kind}_data"] for r in ("requests", "responses"))
    d = {"sms_active": m["sms_active"], "sm_issue": m["sm_issue"], "tensor_active": m["tensor_active"],
         "dram_rw": m["dram_read_bandwidth"] + m["dram_write_bandwidth"],
         "nvlink_tx_user": nv("tx", "user"), "nvlink_rx_user": nv("rx", "user"),
         "nvlink_user": nv("tx", "user") + nv("rx", "user"),
         "nvlink_proto": nv("tx", "protocol") + nv("rx", "protocol"),
         "pcie_rxtx": m["pcie_rx_throughput"] + m["pcie_tx_throughput"],
         "gpc_mhz": m["gpc_clock_frequency"] / 1e6}
    return d


def fit_cells(act: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    A = act[features].to_numpy(float)
    b = act.p_dyn.to_numpy(float)
    coef = nnls(A, b)
    return coef, A @ coef


def energy_equiv(coef: dict[str, float]) -> dict[str, float]:
    """Prices as energy per bit where the feature is a byte rate."""
    out = {}
    if "nvlink_gbps" in coef:
        out["nvlink_pj_per_bit"] = coef["nvlink_gbps"] * 1e3 / 8          # W/(GB/s) = nJ/B
    if "dram_rw" in coef:
        out["dram_pj_per_bit"] = coef["dram_rw"] / HBM_GBPS_PER_PCT * 1e3 / 8
    if "pcie_rxtx" in coef:
        out["pcie_pj_per_bit"] = coef["pcie_rxtx"] / PCIE_GBPS_PER_PCT * 1e3 / 8
    return out


def differential_price(act: pd.DataFrame, traffic_col: str = "nvlink_gbps",
                       min_range_gbps: float = 5.0) -> dict:
    """The quantity the ring actually identifies."""
    out = {}
    for sname, d in act.groupby("segment"):
        x = d[traffic_col].to_numpy(float)
        y = d.p_dyn.to_numpy(float)
        if x.max() - x.min() < min_range_gbps:      # no traffic contrast: nothing to identify
            continue
        x, y = x - x.mean(), y - y.mean()
        slope = float((x * y).sum() / (x * x).sum())
        resid = y - slope * x
        out[sname] = {"w_per_gbps": slope, "rms_resid_w": float(np.sqrt(np.mean(resid ** 2))),
                      "r": float(np.corrcoef(x, y)[0, 1]),
                      "traffic_range_gbps": [float(d[traffic_col].min()), float(d[traffic_col].max())]}
    v = np.array([r["w_per_gbps"] for r in out.values()])
    if len(v):
        out["pooled"] = {"w_per_gbps_mean": float(v.mean()), "w_per_gbps_sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                         "pj_per_bit": float(v.mean() * 1e3 / 8), "n_segments": int(len(v))}
    return out


def differential_price_by_direction(act: pd.DataFrame, min_range_gbps: float = 5.0) -> dict:
    out = {}
    for sname, d in act.groupby("segment"):
        tx, rx = d.nvlink_tx_gbps.to_numpy(float), d.nvlink_rx_gbps.to_numpy(float)
        y = d.p_dyn.to_numpy(float)
        if max(tx.max() - tx.min(), rx.max() - rx.min()) < min_range_gbps:
            continue
        A = np.column_stack([tx - tx.mean(), rx - rx.mean()])
        coef, *_ = np.linalg.lstsq(A, y - y.mean(), rcond=None)
        resid = y - y.mean() - A @ coef
        out[sname] = {"tx_w_per_gbps": float(coef[0]), "rx_w_per_gbps": float(coef[1]),
                      "rms_resid_w": float(np.sqrt(np.mean(resid ** 2)))}
    if out:
        tx = np.array([r["tx_w_per_gbps"] for r in out.values()])
        rx = np.array([r["rx_w_per_gbps"] for r in out.values()])
        out["pooled"] = {"tx_w_per_gbps_mean": float(tx.mean()), "tx_w_per_gbps_sd": float(tx.std(ddof=1)) if len(tx) > 1 else 0.0,
                         "rx_w_per_gbps_mean": float(rx.mean()), "rx_w_per_gbps_sd": float(rx.std(ddof=1)) if len(rx) > 1 else 0.0,
                         "n_segments": int(len(tx))}
    return out


def sampler_shift(run: Path, p: pd.DataFrame, col: str, df: pd.DataFrame) -> dict | None:
    def mean_between(a, b):
        w = p[(p.t_wall >= a + 2) & (p.t_wall < b - 0.5)]
        return w.groupby("gpu")[col].mean()
    try:
        stamps = {k: float((run / f"{k}.txt").read_text().split()[0])
                  for k in ("idle_nosampler_start", "idle_nosampler_stop",
                            "idle_end_nosampler_start", "idle_end_nosampler_stop")}
    except (OSError, IndexError, ValueError):
        return None
    pre = mean_between(stamps["idle_nosampler_start"], stamps["idle_nosampler_stop"])
    post = mean_between(stamps["idle_end_nosampler_start"], stamps["idle_end_nosampler_stop"])
    s_pre = df[df.segment == "idle"].set_index("gpu").power_w
    s_post = df[df.segment == "idle_end"].set_index("gpu").power_w
    return {"idle_nosampler_w": pre.round(2).to_dict(), "idle_sampled_w": s_pre.round(2).to_dict(),
            "idle_end_nosampler_w": post.round(2).to_dict(), "idle_end_sampled_w": s_post.round(2).to_dict(),
            "shift_pre_w": float((s_pre - pre).mean()), "shift_post_w": float((s_post - post).mean())}


def identifiability(act: pd.DataFrame, features: list[str], n_boot: int = 500,
                    seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    loso = {}
    for sname in sorted(act.segment.unique()):
        sub = act[act.segment != sname]
        coef, _ = fit_cells(sub, features)
        A = act.loc[act.segment == sname, features].to_numpy(float)
        pred = A @ coef
        meas = act.loc[act.segment == sname, "p_dyn"].to_numpy(float)
        loso[sname] = {"coef": dict(zip(features, map(float, coef))),
                       "held_out_mae_w": float(np.mean(np.abs(meas - pred))),
                       "held_out_bias_w": float(np.mean(pred - meas))}
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(act), len(act))
        coef, _ = fit_cells(act.iloc[idx], features)
        boots.append(coef)
    boots = np.array(boots)
    ci = {f: [float(np.percentile(boots[:, i], 2.5)), float(np.percentile(boots[:, i], 97.5))]
          for i, f in enumerate(features)}
    A = act[features].to_numpy(float)
    sc = A.std(0)
    sc[sc == 0] = 1.0
    cond = float(np.linalg.cond((A - A.mean(0)) / sc))
    corr = np.corrcoef(A.T)
    return {"leave_one_segment_out": loso, "bootstrap_ci95": ci,
            "design_condition_number": cond,
            "feature_correlation": {f: dict(zip(features, np.round(corr[i], 3).tolist()))
                                    for i, f in enumerate(features)}}


def plot_offsets(act: pd.DataFrame, dp: dict, path: Path, label: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("plot skipped:", e)
        return
    segs = [s for s in dp if s != "pooled"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, sn in enumerate(segs):
        d = act[act.segment == sn]
        x, y = d.nvlink_gbps.to_numpy(), d.p_dyn.to_numpy()
        ax[0].scatter(x, y, s=22, color=f"C{i}", label=sn)
        for xx, yy, g in zip(x, y, d.gpu):
            ax[0].annotate(str(g), (xx, yy), fontsize=6, xytext=(2, 2), textcoords="offset points")
        m = dp["pooled"]["w_per_gbps_mean"]
        xs = np.array([0, x.max()])
        ax[0].plot(xs, y.mean() + m * (xs - x.mean()), color=f"C{i}", lw=0.8, alpha=0.6)
    ax[0].set_xlabel("NVLink traffic, GB/s (RX+TX, calibrated)")
    ax[0].set_ylabel("power above idle floor, W")
    ax[0].set_title(f"{label}: per-GPU dynamic power vs NVLink traffic\n"
                    f"pooled slope {dp['pooled']['w_per_gbps_mean']:.3f} W per GB/s", fontsize=9)
    ax[0].legend(fontsize=7)
    for i, sn in enumerate(segs):
        d = act[act.segment == sn]
        om = d.p_dyn - d.p_dyn.mean()
        op = d.p_dyn_pred - d.p_dyn_pred.mean()
        ax[1].plot(d.gpu, om, "o-", color=f"C{i}", lw=0.8, ms=4, label=f"{sn} measured")
        ax[1].plot(d.gpu, op, "x--", color=f"C{i}", lw=0.8, ms=4, alpha=0.7)
    ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].set_xlabel("GPU (NVML index)")
    ax[1].set_ylabel("offset from stack mean, W")
    ax[1].set_title("per-GPU offsets: measured (o) vs joint fit (x)", fontsize=9)
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bin-s", type=float, default=0.05)
    a = ap.parse_args()
    run = Path(a.run_dir)
    label = a.label or run.name
    out = Path(a.out) if a.out else Path("../results/power_analysis") / f"{label}_gpm"
    out.mkdir(parents=True, exist_ok=True)

    csvs = sorted(run.glob("gpumetrics_*.csv.gz"))
    csvs = [c for c in csvs if "metricsonly" not in c.name] or csvs
    gm = GpuMetrics.load(csvs[0])
    print(f"metrics: {csvs[0].name} fs={gm.fs:.0f} Hz span={gm.t[-1]-gm.t[0]:.1f} s gpus={gm.uuids}")
    feats = derived(gm)

    p = pd.read_csv(run / "power.csv")
    col = "power_w_inst" if p["power_w_inst"].notna().mean() > 0.99 else "power_w"
    uuid_by_nvml = p.groupby("gpu").uuid.first().to_dict()
    nvml_by_uuid = {v: k for k, v in uuid_by_nvml.items()}
    segs = json.load(open(run / "segments.json"))["segments"]

    rows = []
    for s in segs:
        lo, hi = s["t_start"] + SETTLE_S, s["t_stop"] - TAIL_S
        if hi <= lo:
            continue
        sel = (gm.t >= lo) & (gm.t < hi)
        w = p[(p.t_wall >= lo) & (p.t_wall < hi)]
        for j, uu in enumerate(gm.uuids):
            g = nvml_by_uuid.get(uu)
            if g is None:
                continue
            d = w[w.gpu == g]
            row = {"segment": s["name"], "gpu": g, "uuid": uu, "n_metric": int(sel.sum()),
                   "power_w": d[col].mean(), "temp_c": d.temp_c.mean(), "sm_mhz": d.sm_mhz.mean(),
                   "util_gpu": d.util_gpu.mean()}
            for k, v in feats.items():
                row[k] = float(np.mean(v[sel, j])) if sel.any() else np.nan
            rows.append(row)
    df = pd.DataFrame(rows)

    pct_by_seg = {}
    for sn, d in df.groupby("segment"):
        cell = {}
        for u, tx, rx in zip(d.uuid, d.nvlink_tx_user, d.nvlink_rx_user):
            cell[(u, "tx")] = tx
            cell[(u, "rx")] = rx
        pct_by_seg[sn] = cell
    cal = nvlink_cal.calibrate(run, pct_by_seg)
    if cal:
        scale = cal["scale_gbps_per_pct"]
        df["nvlink_gbps"] = [scale.get(u, 0.0) * v for u, v in zip(df.uuid, df.nvlink_user)]
        df["nvlink_tx_gbps"] = [scale.get(u, 0.0) * v for u, v in zip(df.uuid, df.nvlink_tx_user)]
        df["nvlink_rx_gbps"] = [scale.get(u, 0.0) * v for u, v in zip(df.uuid, df.nvlink_rx_user)]
        json.dump(cal, open(out / "nvlink_scale.json", "w"), indent=1)
        print("\nNVLink percent -> GB/s scale per GPU (from nvlink_counters.log)")
        for g, u in sorted(uuid_by_nvml.items()):
            d = cal["txrx_rel_diff"].get(u)
            print(f"  gpu {g}: {scale.get(u, 0.0):5.2f} GB/s per pct"
                  f"  (+-{100 * cal['rel_spread'].get(u, 0.0):.1f} %,"
                  f" n={cal['n_samples'].get(u, 0)},"
                  f" tx/rx diff {'n/a' if d is None else f'{100 * d:.1f} %'})")
    else:
        df["nvlink_gbps"] = df.nvlink_user
        df["nvlink_tx_gbps"], df["nvlink_rx_gbps"] = df.nvlink_tx_user, df.nvlink_rx_user
        print("\nWARNING: no nvlink_counters.log; NVLink percent used unscaled and "
              "is NOT comparable across GPUs on this node")
    df.to_csv(out / "segment_table.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(df.round(2).to_string())

    idle = df[df.segment.isin(["idle", "idle_end"])]
    floor = {}
    for g, d in idle.groupby("gpu"):
        if len(d) >= 2 and d.temp_c.nunique() > 1:
            slope = np.polyfit(d.temp_c, d.power_w, 1)
            floor[g] = (slope[0], slope[1])
        else:
            floor[g] = (0.0, d.power_w.mean())
    act = df[~df.segment.isin(["idle", "idle_end"])].copy()
    act["p_idle_ref"] = [floor[g][0] * t + floor[g][1] for g, t in zip(act.gpu, act.temp_c)]
    act["p_dyn"] = act.power_w - act.p_idle_ref
    coef, pred = fit_cells(act, FEATURES)
    b = act.p_dyn.to_numpy(float)
    act["p_dyn_pred"] = pred
    act["resid"] = b - pred
    print("\nNNLS W per unit (nvlink_gbps in W per GB/s):", dict(zip(FEATURES, np.round(coef, 3))))
    print(f"fit rms residual {np.sqrt(np.mean(act.resid**2)):.2f} W over {len(act)} cells")
    prices = dict(zip(FEATURES, map(float, coef)))
    print("energy equivalents:", {k: round(v, 2) for k, v in energy_equiv(prices).items()})
    ident = identifiability(act, FEATURES)
    print(f"design condition number {ident['design_condition_number']:.1f}")
    print("bootstrap 95 % CI:", {k: [round(x, 3) for x in v] for k, v in ident["bootstrap_ci95"].items()})
    print("leave-one-segment-out:")
    for sn, r in ident["leave_one_segment_out"].items():
        print(f"  {sn:16s} held-out MAE {r['held_out_mae_w']:5.1f} W bias {r['held_out_bias_w']:+5.1f} W  "
              + " ".join(f"{k}={v:.3f}" for k, v in r["coef"].items()))
    alt_feats = [f for f in FEATURES if f != "dram_rw"]
    coef_alt, pred_alt = fit_cells(act, alt_feats)
    print("without dram_rw:", dict(zip(alt_feats, np.round(coef_alt, 3))),
          f"rms {np.sqrt(np.mean((b - pred_alt) ** 2)):.2f} W")
    print(act[["segment", "gpu", "power_w", "p_idle_ref", "p_dyn", "p_dyn_pred", "resid", "nvlink_gbps", "sms_active", "tensor_active"]].round(2).to_string())

    dp = differential_price(act)
    print("\nwithin-segment differential price, NVLink relative to PCIe relay (W per GB/s):")
    for sn, r in dp.items():
        if sn == "pooled":
            print(f"  pooled {r['w_per_gbps_mean']:.3f} +- {r['w_per_gbps_sd']:.3f} W/GB/s "
                  f"= {r['pj_per_bit']:.1f} pJ/bit over {r['n_segments']} segments")
        else:
            print(f"  {sn:16s} {r['w_per_gbps']:.3f} W/GB/s  r={r['r']:.3f}  resid {r['rms_resid_w']:.2f} W")
    dpd = differential_price_by_direction(act)
    if "pooled" in dpd:
        r = dpd["pooled"]
        print(f"  by direction: TX {r['tx_w_per_gbps_mean']:.3f} +- {r['tx_w_per_gbps_sd']:.3f}, "
              f"RX {r['rx_w_per_gbps_mean']:.3f} +- {r['rx_w_per_gbps_sd']:.3f} W per GB/s "
              f"(residual {np.mean([v['rms_resid_w'] for k, v in dpd.items() if k != 'pooled']):.2f} W)")
    shift = sampler_shift(run, p, col, df)
    if shift:
        print(f"\nsampler idle shift: +{shift['shift_pre_w']:.1f} W (start), +{shift['shift_post_w']:.1f} W (end)")

    # per-segment cross-GPU spread explained
    spread = []
    for sname, d in act.groupby("segment"):
        dev_meas = d.p_dyn - d.p_dyn.mean()
        dev_pred = d.p_dyn_pred - d.p_dyn_pred.mean()
        r = np.corrcoef(dev_meas, dev_pred)[0, 1] if len(d) > 2 and dev_meas.std() > 0 and dev_pred.std() > 0 else np.nan
        spread.append({"segment": sname, "spread_meas_w": float(d.p_dyn.max() - d.p_dyn.min()),
                       "spread_pred_w": float(d.p_dyn_pred.max() - d.p_dyn_pred.min()),
                       "r_offsets": float(r), "rms_offset_resid_w": float(np.sqrt(np.mean((dev_meas - dev_pred) ** 2)))})
    spread = pd.DataFrame(spread)
    print("\nper-segment cross-GPU offsets, measured vs counter-predicted")
    print(spread.round(2).to_string())

    res = {"label": label, "power_column": col, "fs_hz": gm.fs, "features": FEATURES,
           "coef_w_per_unit": prices,
           "energy_equiv": energy_equiv(prices),
           "identifiability": ident,
           "coef_without_dram": dict(zip(alt_feats, map(float, coef_alt))),
           "nvlink_cal": cal,
           "idle_floor_per_gpu": {int(g): {"w_per_c": float(s), "intercept_w": float(i)} for g, (s, i) in floor.items()},
           "idle_floor_by_uuid": {uuid_by_nvml[g]: {"w_per_c": float(s), "intercept_w": float(i)}
                                  for g, (s, i) in floor.items()},
           "differential_price": dp,
           "differential_price_by_direction": dpd,
           "sampler_shift": shift,
           "fit_rms_w": float(np.sqrt(np.mean(act.resid ** 2))),
           "segments": act.round(4).to_dict("records"), "spread": spread.round(4).to_dict("records")}
    json.dump(res, open(out / "gpm_cal.json", "w"), indent=1, default=str)
    plot_offsets(act, dp, out / "gpm_cal.png", label)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
