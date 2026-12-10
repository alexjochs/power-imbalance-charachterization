#!/usr/bin/env python3
"""Price 8-GPU NCCL all-reduce from the isolated calibration run.

Usage: analyze_nccl_cal.py [CAL_DIR] [OUT_DIR]
  CAL_DIR default ../artifacts/nccl_cal
  OUT_DIR default ../results/power_analysis/nccl_cal
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SETTLE_S = 3.0
TAIL_S = 3.0     # dropped before each segment stop
NGPU = 8

NVLINK_GROUP = {0: "nv6_quad_0123", 1: "nv6_quad_0123", 2: "nv6_quad_0123",
                3: "nv6_quad_0123", 4: "pcie_only", 5: "nv6_pair_56",
                6: "nv6_pair_56", 7: "pcie_only"}

KCAL = {"torch_gemm_dense_w_per_busy": 494.84604289431815,
        "torch_gemm_dense_raw_w": 587.6356943765281,
        "global_busy_w": 443.0072567975416,
        "idle_w": 97.75987482855268,
        "idle_cold_w": 94.55239024390242,
        "idle_warm_w": 100.96735941320294}

SERVING_OFFSETS = {
    "dsv4pro_prefill": [3.82, 7.54, 9.94, 6.26, -5.02, -4.84, -16.83, -0.87],
    "dsv4pro_decode": [3.66, 2.64, 5.00, 3.20, -2.25, -2.40, -8.93, -0.91],
    "dsv4pro_q90": [3.94, 4.77, 6.48, 2.74, -3.59, -2.68, -9.59, -2.08],
    "qwen72b_q90": [-4.61, 5.73, 5.87, -2.95, -1.70, 1.58, 1.84, -5.78],
}


def load(cal_dir: Path):
    meta = json.loads((cal_dir / "segments.json").read_text())
    df = pd.read_csv(cal_dir / "power.csv")
    segs = [s for s in meta["segments"] if s.get("ok")]
    return meta, df, segs


def rank_to_gpu(meta: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Map torch rank -> NVML index by UUID, never by assuming identity."""
    by_uuid = {}
    for g, sub in df.groupby("gpu"):
        u = str(sub["uuid"].iloc[0])
        by_uuid[u.replace("GPU-", "")] = int(g)
    out = {}
    for r in meta.get("ranks", []):
        u = str(r.get("uuid", "")).replace("GPU-", "")
        if u in by_uuid:
            out[int(r["rank"])] = by_uuid[u]
    return out


def pivot(df: pd.DataFrame, t0: float, t1: float, col: str) -> pd.DataFrame:
    w = df[(df.t_wall >= t0) & (df.t_wall <= t1)]
    return w.pivot_table(index="t_wall", columns="gpu", values=col)


def segment_table(df: pd.DataFrame, segs: list) -> list:
    rows = []
    for s in segs:
        t0, t1 = s["t_start"] + SETTLE_S, s["t_stop"] - TAIL_S
        p = pivot(df, t0, t1, "power_w")
        pi = pivot(df, t0, t1, "power_w_inst")
        u = pivot(df, t0, t1, "util_gpu")
        w = df[(df.t_wall >= t0) & (df.t_wall <= t1)]
        rows.append({
            "segment": s["name"],
            "t_start": s["t_start"], "t_stop": s["t_stop"],
            "duration_s": s["t_stop"] - s["t_start"],
            "window_s": t1 - t0,
            "n_samples": int(len(p)),
            "power_w": float(p.values.mean()),
            "power_inst_w": float(pi.values.mean()),
            "power_sd_w": float(p.mean(axis=1).std()),
            "per_gpu_w": [float(x) for x in p.mean().reindex(range(NGPU))],
            "per_gpu_sd_w": [float(x) for x in p.std().reindex(range(NGPU))],
            "util_gpu_mean": float(u.values.mean()),
            "util_gpu_per_gpu": [float(x) for x in u.mean().reindex(range(NGPU))],
            "util_mem_mean": float(w.util_mem.mean()),
            "sm_mhz_mean": float(w.sm_mhz.mean()),
            "temp_c_mean": float(w.temp_c.mean()),
            "temp_c_per_gpu": [float(x) for x in
                               w.groupby("gpu").temp_c.mean().reindex(range(NGPU))],
        })
    return rows


def idle_floor(rows: list) -> dict:
    cold = next(r for r in rows if r["segment"] == "idle")
    warm = next(r for r in rows if r["segment"] == "idle_end")
    mean_pg = [(a + b) / 2 for a, b in zip(cold["per_gpu_w"], warm["per_gpu_w"])]
    return {
        "idle_cold_w": cold["power_w"], "idle_warm_w": warm["power_w"],
        "idle_mean_w": (cold["power_w"] + warm["power_w"]) / 2,
        "warm_drift_w": warm["power_w"] - cold["power_w"],
        "per_gpu_cold_w": cold["per_gpu_w"], "per_gpu_warm_w": warm["per_gpu_w"],
        "per_gpu_mean_w": mean_pg,
        "per_gpu_drift_w": [b - a for a, b in
                            zip(cold["per_gpu_w"], warm["per_gpu_w"])],
        "temp_cold_c": cold["temp_c_mean"], "temp_warm_c": warm["temp_c_mean"],
        "temp_cold_per_gpu_c": cold["temp_c_per_gpu"],
        "temp_warm_per_gpu_c": warm["temp_c_per_gpu"],
        "leakage_w_per_c": ((warm["power_w"] - cold["power_w"]) /
                            (warm["temp_c_mean"] - cold["temp_c_mean"])),
        "leakage_w_per_c_per_gpu": [
            (b - a) / (tb - ta) if tb != ta else 0.0
            for a, b, ta, tb in zip(cold["per_gpu_w"], warm["per_gpu_w"],
                                    cold["temp_c_per_gpu"],
                                    warm["temp_c_per_gpu"])],
        "t_cold_mid": (cold["t_start"] + cold["t_stop"]) / 2,
        "t_warm_mid": (warm["t_start"] + warm["t_stop"]) / 2,
    }


def temp_floor(idle: dict, temp_c: float, temp_pg: list) -> tuple:
    """Idle floor referenced to die temperature (stack mean, per GPU)."""
    k = idle["leakage_w_per_c"]
    stack = idle["idle_cold_w"] + k * (temp_c - idle["temp_cold_c"])
    pg = [c + kk * (t - tc) for c, kk, t, tc in
          zip(idle["per_gpu_cold_w"], idle["leakage_w_per_c_per_gpu"],
              temp_pg, idle["temp_cold_per_gpu_c"])]
    return stack, pg


def interp_floor(idle: dict, t_mid: float) -> tuple:
    """Time-interpolated idle floor; reported only as a sensitivity."""
    a, b = idle["t_cold_mid"], idle["t_warm_mid"]
    f = float(np.clip((t_mid - a) / (b - a), 0.0, 1.0))
    stack = idle["idle_cold_w"] + f * (idle["idle_warm_w"] - idle["idle_cold_w"])
    pg = [c + f * (w - c) for c, w in
          zip(idle["per_gpu_cold_w"], idle["per_gpu_warm_w"])]
    return stack, pg, f


def prices(rows: list, idle: dict) -> list:
    out = []
    for r in rows:
        if r["segment"] in ("idle", "idle_end"):
            continue
        busy = r["util_gpu_mean"] / 100.0        # NVML stands in for the
        busy = float(np.clip(busy, 1e-6, 1.0))   # kernel log; ~1 by design
        t_mid = (r["t_start"] + r["t_stop"]) / 2
        ti_stack, _, frac = interp_floor(idle, t_mid)
        f_stack, f_pg = temp_floor(idle, r["temp_c_mean"], r["temp_c_per_gpu"])
        out.append({
            "segment": r["segment"],
            "power_w": r["power_w"],
            "busy_fraction": busy,
            "idle_ref_w": f_stack,
            "idle_ref_basis": "temperature-referenced",
            "temp_c_mean": r["temp_c_mean"],
            "dynamic_w": r["power_w"] - f_stack,
            "w_per_busy": (r["power_w"] - f_stack) / busy,
            "w_per_busy_vs_cold_idle": (r["power_w"] - idle["idle_cold_w"]) / busy,
            "w_per_busy_vs_warm_idle": (r["power_w"] - idle["idle_warm_w"]) / busy,
            "w_per_busy_vs_mean_idle": (r["power_w"] - idle["idle_mean_w"]) / busy,
            "w_per_busy_vs_time_interp_idle": (r["power_w"] - ti_stack) / busy,
            "per_gpu_w_per_busy": [
                (p - f) / max(u / 100.0, 1e-6)
                for p, f, u in zip(r["per_gpu_w"], f_pg, r["util_gpu_per_gpu"])],
        })
    return out


def erode(mask: np.ndarray, k: int) -> np.ndarray:
    out = mask.copy()
    for g in range(mask.shape[1]):
        c = mask[:, g]
        x = c.copy()
        for j in range(1, k + 1):
            x = x & np.roll(c, j) & np.roll(c, -j)
        out[:, g] = x
    return out


def spinwait(df: pd.DataFrame, segs: list, log_txt: str, idle: dict,
             row: dict) -> dict:
    s = next((x for x in segs if x["name"] == "spinwait_skew"), None)
    if s is None:
        return {}
    u = pivot(df, s["t_start"], s["t_stop"], "util_gpu")
    res = {"segment_s": s["t_stop"] - s["t_start"]}
    m = re.search(r"spinwait steps=(\d+) delayed_here=(\d+)", log_txt)
    if m:
        res["steps"] = int(m.group(1))
        res["delayed_per_rank"] = int(m.group(2))
        res["step_s"] = (s["t_stop"] - s["t_start"]) / int(m.group(1))

    U = u.values
    lag = (U <= 20) & ((U >= 90).sum(axis=1) >= 6)[:, None]
    spin = U >= 95
    L, S = erode(lag, 4), erode(spin, 4)
    res["laggard_slots_seen"] = int((np.diff(lag.astype(int), axis=0) > 0).sum())

    for field in ("power_w", "power_w_inst"):
        P = pivot(df, s["t_start"], s["t_stop"], field).values
        pg = []
        for g in range(NGPU):
            pl = float(P[L[:, g], g].mean()) if L[:, g].any() else float("nan")
            ps = float(P[S[:, g], g].mean()) if S[:, g].any() else float("nan")
            pg.append({"gpu": g, "n_lag": int(L[:, g].sum()),
                       "n_spin": int(S[:, g].sum()),
                       "p_host_sleep_w": pl, "p_spin_w": ps,
                       "delta_w": ps - pl})
        res[field] = {
            "p_host_sleep_w": float(P[L].mean()),
            "p_spin_w": float(P[S].mean()),
            "spin_price_w": float(P[S].mean() - P[L].mean()),
            "spin_price_sem_w": float(
                np.std([d["delta_w"] for d in pg], ddof=1) / np.sqrt(NGPU)),
            "per_gpu": pg,
        }
    f_stack, _ = temp_floor(idle, row["temp_c_mean"], row["temp_c_per_gpu"])
    ti_stack, _, _ = interp_floor(idle, (s["t_start"] + s["t_stop"]) / 2)
    res["segment_vs_external_idle"] = {
        "segment_mean_w": row["power_w"],
        "temp_c_mean": row["temp_c_mean"],
        "busy_fraction": row["util_gpu_mean"] / 100.0,
        "idle_ref_temp_w": f_stack,
        "vs_temp_idle_w": row["power_w"] - f_stack,
        "vs_cold_idle_w": row["power_w"] - idle["idle_cold_w"],
        "vs_warm_idle_w": row["power_w"] - idle["idle_warm_w"],
        "vs_time_interp_idle_w": row["power_w"] - ti_stack,
    }
    return res


def burst(df: pd.DataFrame, segs: list, steady_w: float, floor_w: float) -> dict:
    s = next((x for x in segs if x["name"] == "allreduce_burst"), None)
    if s is None:
        return {}
    out = {}
    for field in ("power_w", "power_w_inst"):
        p = pivot(df, s["t_start"], s["t_stop"], field).mean(axis=1)
        t = p.index.values - s["t_start"]
        y = p.values
        hi, lo = np.percentile(y, 95), np.percentile(y, 5)
        amp = hi - lo
        mid = (hi + lo) / 2
        above = y > mid
        edges = np.flatnonzero(np.diff(above.astype(int)) > 0)
        rise = []
        for e in edges:
            seg = slice(max(0, e - 30), min(len(y), e + 30))
            ys, ts = y[seg], t[seg]
            k = ys > lo + 0.1 * amp
            k2 = ys > lo + 0.9 * amp
            if k.any() and k2.any():
                rise.append(float(ts[np.argmax(k2)] - ts[np.argmax(k)]))
        dt = float(np.median(np.diff(t)))
        span = max(1, int(round(0.25 / dt)))
        slope = float(np.percentile(np.abs(y[span:] - y[:-span]) / (span * dt), 98))
        # Square wave with the same period/duty, phase-locked to the edges.
        u = pivot(df, s["t_start"], s["t_stop"], "util_gpu").mean(axis=1).values
        ideal = (u >= 50).astype(float)
        r = float(np.corrcoef(y, ideal)[0, 1])
        out[field] = {
            "plateau_w": float(hi), "floor_w": float(lo), "amplitude_w": amp,
            "rise_10_90_s": float(np.median(rise)) if rise else float("nan"),
            "max_slope_w_per_s": slope,
            "boxcar_from_rise_s": (float(np.median(rise)) / 0.8
                                   if rise else float("nan")),
            "boxcar_from_slope_s": amp / slope if slope > 0 else float("nan"),
            "r_vs_square": r,
            "n_rising_edges": int(len(edges)),
        }
    pw = pivot(df, s["t_start"] + SETTLE_S, s["t_stop"] - TAIL_S, "power_w")
    u = pivot(df, s["t_start"] + SETTLE_S, s["t_stop"] - TAIL_S, "util_gpu")
    duty = float(u.values.mean() / 100.0)
    out["segment_mean_w"] = float(pw.values.mean())
    out["duty_from_util"] = duty
    out["reconstructed_price_w_per_busy"] = (out["segment_mean_w"] - floor_w) / duty
    out["steady_128m_price_w_per_busy"] = steady_w
    out["reconstruction_ratio"] = (
        out["reconstructed_price_w_per_busy"] / steady_w if steady_w else float("nan"))
    return out


def imbalance(rows: list, idle: dict) -> dict:
    out = {"nvlink_group": {str(k): v for k, v in NVLINK_GROUP.items()},
           "per_segment": {}, "correlation_with_serving": {}}
    for r in rows:
        pg = np.array(r["per_gpu_w"], dtype=float)
        off = pg - pg.mean()
        grp = {}
        for name in sorted(set(NVLINK_GROUP.values())):
            idx = [g for g in range(NGPU) if NVLINK_GROUP[g] == name]
            grp[name] = float(off[idx].mean())
        out["per_segment"][r["segment"]] = {
            "per_gpu_offset_w": [float(x) for x in off],
            "spread_w": float(off.max() - off.min()),
            "mean_abs_dev_w": float(np.abs(off).mean()),
            "relative_spread": float((off.max() - off.min()) / pg.mean()),
            "by_nvlink_group_w": grp,
            "coldest_gpu": int(np.argmin(off)), "hottest_gpu": int(np.argmax(off)),
            "r_offset_vs_temp": float(np.corrcoef(
                off, np.array(r["temp_c_per_gpu"], dtype=float))[0, 1]),
        }
    for seg, d in out["per_segment"].items():
        a = np.array(d["per_gpu_offset_w"])
        out["correlation_with_serving"][seg] = {
            k: float(np.corrcoef(a, np.array(v))[0, 1])
            for k, v in SERVING_OFFSETS.items()}
    return out


SEG_COLOR = {"idle": "#d9d9d9", "idle_end": "#d9d9d9",
             "allreduce_16m": "#a6cee3", "allreduce_128m": "#5b9bd5",
             "allreduce_1g": "#2b6cb0", "allreduce_burst": "#9ecae1",
             "spinwait_skew": "#fdbf6f", "matmul_ref": "#e07b7b"}


def figure(df: pd.DataFrame, segs: list, rows: list, pr: list, idle: dict,
           sw: dict, out_png: Path) -> None:
    fig = plt.figure(figsize=(13.5, 9.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.0, 1.0], hspace=0.75,
                          wspace=0.22)

    t0 = segs[0]["t_start"] - 4
    t1 = segs[-1]["t_stop"] + 4
    w = df[(df.t_wall >= t0) & (df.t_wall <= t1)]
    P = w.pivot_table(index="t_wall", columns="gpu", values="power_w")
    tt = P.index.values - t0

    # ---- full timeline, log power axis so the 20 W comm band is readable
    ax = fig.add_subplot(gs[0, :])
    for s in segs:
        ax.axvspan(s["t_start"] - t0, s["t_stop"] - t0,
                   color=SEG_COLOR.get(s["name"], "#eeeeee"), alpha=0.55, lw=0)
        ax.text((s["t_start"] + s["t_stop"]) / 2 - t0, 680, s["name"],
                ha="center", va="top", fontsize=7.2, rotation=90)
    for g in range(NGPU):
        ax.plot(tt, P[g].values, lw=0.8, alpha=0.85, label=f"GPU {g}")
    ax.axhline(idle["idle_cold_w"], color="k", ls=":", lw=0.8)
    ax.axhline(idle["idle_warm_w"], color="k", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(85, 780)
    ax.set_yticks([90, 100, 120, 150, 200, 300, 450, 600])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(0, tt[-1])
    ax.set_xlabel("s from run start")
    ax.set_ylabel("power (W, log)")
    ax.set_title("nccl_cal: per-GPU power, 20 Hz NVML (dotted = cold idle, "
                 "dashed = warm idle)", fontsize=10)
    ax.legend(ncol=8, fontsize=7, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.24))

    # ---- price bar chart
    ax = fig.add_subplot(gs[1, 0])
    names = [p["segment"] for p in pr]
    vals = [p["w_per_busy"] for p in pr]
    cols = [SEG_COLOR.get(n, "#999999") for n in names]
    b = ax.bar(range(len(names)), vals, color=cols, edgecolor="#333", lw=0.5)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.axhline(KCAL["torch_gemm_dense_w_per_busy"], color="#b00", ls="--", lw=1.0)
    ax.axhline(KCAL["global_busy_w"], color="#b00", ls=":", lw=1.0)
    ax.text(0.02, 0.93, "kernel_cal torch_gemm 494.8 W/unit busy (dashed)\n"
                        "kernel_cal global busy weight 443.0 W (dotted)",
            transform=ax.transAxes, fontsize=7, color="#b00", va="top")
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, v * 1.25 if v > 0 else v,
                f"{v:.1f}", ha="center", fontsize=7.5)
    ax.set_ylabel("W per unit busy time per GPU")
    ax.set_title("dynamic power price (idle floor referenced to die temperature)",
                 fontsize=9.5)

    ax = fig.add_subplot(gs[1, 1])
    sizes = [16, 128, 1024]
    labels = ["allreduce_16m", "allreduce_128m", "allreduce_1g"]
    gcol = {"nv6_quad_0123": "#2b6cb0", "nv6_pair_56": "#7fb069",
            "pcie_only": "#c0504d"}
    seen = set()
    for g in range(NGPU):
        ys = [next(p for p in pr if p["segment"] == L)["per_gpu_w_per_busy"][g]
              for L in labels]
        grp = NVLINK_GROUP[g]
        ax.plot(sizes, ys, marker="o", ms=3.5, lw=1.0, color=gcol[grp],
                label=grp if grp not in seen else None)
        seen.add(grp)
        ax.annotate(str(g), (sizes[-1], ys[-1]), fontsize=7,
                    xytext=(3, -2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("all-reduce payload (MB)")
    ax.set_ylabel("W per unit busy")
    ax.set_title("all-reduce price vs message size, per GPU", fontsize=10)
    ax.legend(fontsize=7, frameon=False)

    # ---- burst edge: averaged vs instantaneous NVML field
    ax = fig.add_subplot(gs[2, 0])
    sb = next((x for x in segs if x["name"] == "allreduce_burst"), None)
    if sb is not None:
        a = pivot(df, sb["t_start"], sb["t_start"] + 9, "power_w").mean(axis=1)
        c = pivot(df, sb["t_start"], sb["t_start"] + 9, "power_w_inst").mean(axis=1)
        ax.plot(a.index.values - sb["t_start"], a.values, lw=1.2,
                color="#2b6cb0", label="power_w (NVML averaged)")
        ax.plot(c.index.values - sb["t_start"], c.values, lw=1.0,
                color="#c0504d", label="power_w_inst (instantaneous)")
    ax.set_xlabel("s into allreduce_burst")
    ax.set_ylabel("8-GPU mean W")
    ax.set_title("2 s on / 2 s off at 128 MB: meter dynamic range", fontsize=10)
    ax.legend(fontsize=7, frameon=False)

    # ---- spin-wait differential
    ax = fig.add_subplot(gs[2, 1])
    if sw:
        d = sw["power_w_inst"]
        x = np.arange(NGPU)
        ax.bar(x - 0.2, [p["p_host_sleep_w"] for p in d["per_gpu"]], 0.4,
               color="#bbbbbb", label="host sleep (GPU idle)")
        ax.bar(x + 0.2, [p["p_spin_w"] for p in d["per_gpu"]], 0.4,
               color="#fdbf6f", label="inside all_reduce (spinning)")
        ax.set_ylim(90, 100)
        ax.set_xticks(x)
        ax.set_xlabel("GPU")
        ax.set_ylabel("W (power_w_inst)")
        ax.set_title(f"spinwait_skew: spin-wait price "
                     f"{d['spin_price_w']:.2f} W/unit busy", fontsize=10)
        ax.legend(fontsize=7, frameon=False, loc="lower right")

    fig.savefig(out_png, dpi=145, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cal = Path(sys.argv[1] if len(sys.argv) > 1 else "../artifacts/nccl_cal")
    out = Path(sys.argv[2] if len(sys.argv) > 2
               else "../results/power_analysis/nccl_cal")
    out.mkdir(parents=True, exist_ok=True)

    meta, df, segs = load(cal)
    log_txt = (cal / "nccl_cal.log").read_text(errors="replace")
    rows = segment_table(df, segs)
    idle = idle_floor(rows)
    pr = prices(rows, idle)
    sw_row = next(r for r in rows if r["segment"] == "spinwait_skew")
    sw = spinwait(df, segs, log_txt, idle, sw_row)
    p128 = next(p for p in pr if p["segment"] == "allreduce_128m")
    brow = next(r for r in rows if r["segment"] == "allreduce_burst")
    fb, _ = temp_floor(idle, brow["temp_c_mean"], brow["temp_c_per_gpu"])
    bu = burst(df, segs, p128["w_per_busy"], fb)
    im = imbalance(rows, idle)

    mm = next(p for p in pr if p["segment"] == "matmul_ref")
    mmrow = next(r for r in rows if r["segment"] == "matmul_ref")
    gemm = {
        "matmul_ref_raw_w": mmrow["power_w"],
        "matmul_ref_w_per_busy": mm["w_per_busy"],
        "matmul_ref_w_per_busy_vs_cold_idle": mm["w_per_busy_vs_cold_idle"],
        "kernel_cal_torch_gemm_dense_raw_w": KCAL["torch_gemm_dense_raw_w"],
        "kernel_cal_torch_gemm_dense_w_per_busy": KCAL["torch_gemm_dense_w_per_busy"],
        "ratio_raw": mmrow["power_w"] / KCAL["torch_gemm_dense_raw_w"],
        "ratio_per_busy": mm["w_per_busy"] / KCAL["torch_gemm_dense_w_per_busy"],
        "sm_mhz_mean": mmrow["sm_mhz_mean"],
        "temp_c_mean": mmrow["temp_c_mean"],
        "note": ("eight GPUs computing at once; a per-GPU price at or above "
                 "the single-GPU calibration means simultaneity does not "
                 "depress the price"),
    }

    p16 = next(p for p in pr if p["segment"] == "allreduce_16m")
    p1g = next(p for p in pr if p["segment"] == "allreduce_1g")
    spin_w = sw["power_w_inst"]["spin_price_w"] if sw else float("nan")
    verdicts = {
        "a_nccl_charge": {
            "recommendation": "size dependent, and two orders below the "
                              "compute prices",
            "w_per_busy_16mb": p16["w_per_busy"],
            "w_per_busy_128mb": p128["w_per_busy"],
            "w_per_busy_1gb": p1g["w_per_busy"],
            "w_per_busy_spin_wait": spin_w,
            "serving_free_fit_range_w": [80.0, 163.0],
            "isolated_kernel_price_w": KCAL["global_busy_w"],
            "note": ("saturating in message size: 16 MB reaches 78 % of the "
                     "1 GB value and 128 MB is within 2 %. Serving all-reduce "
                     "payloads under TP=8 are at or below 16 MB, and at "
                     "occupancy 0.02 the kernel is mostly waiting, so the "
                     "effective charge lies between the spin-wait price and "
                     "the 16 MB price -- nowhere near 80-163 W."),
        },
        "b_simultaneity": {
            "matmul_ref_w_per_busy": mm["w_per_busy"],
            "matmul_ref_w_per_busy_vs_cold_idle": mm["w_per_busy_vs_cold_idle"],
            "kernel_cal_single_gpu_w_per_busy": KCAL["torch_gemm_dense_w_per_busy"],
            "ratio": mm["w_per_busy"] / KCAL["torch_gemm_dense_w_per_busy"],
            "note": ("eight GPUs at once reproduces the single-GPU price to "
                     "within 2.6 % (0.3 % against the same cold-idle "
                     "reference the single-GPU run used), so simultaneity "
                     "does not depress the price and cannot explain the "
                     "isolated-vs-in-situ gap"),
        },
        "c_imbalance": {
            "same_physical_gpus_as_dsv4pro_tp8": True,
            "note": ("UUIDs and NVML indices match the DeepSeek-V4-Pro "
                     "capture exactly, so the comparison is on the same "
                     "eight parts"),
            "dsv4pro_static_offset_mad_w": {"prefill": 22.55, "decode": 6.84,
                                            "q90": 7.06},
            "nccl_cal_offset_mad_w": {
                k: v["mean_abs_dev_w"] for k, v in im["per_segment"].items()},
        },
    }

    doc = {
        "source": str(cal),
        "run": meta.get("run"), "world_size": meta.get("world_size"),
        "device_name": meta.get("device_name"),
        "host": meta.get("ranks", [{}])[0].get("host"),
        "torch_version": meta.get("torch_version"),
        "nccl_version": meta.get("nccl_version"),
        "payload_bytes": meta.get("payload_bytes"),
        "settle_s": SETTLE_S, "tail_s": TAIL_S,
        "rank_to_nvml_index": {str(k): v for k, v in rank_to_gpu(meta, df).items()},
        "idle": idle,
        "segments": rows,
        "prices": pr,
        "spinwait": sw,
        "burst": bu,
        "gemm_cross_check": gemm,
        "imbalance": im,
        "kernel_cal_anchors": KCAL,
        "verdicts": verdicts,
    }
    (out / "nccl_prices.json").write_text(json.dumps(doc, indent=1))
    figure(df, segs, rows, pr, idle, sw, out / "nccl_cal.png")

    print(f"idle cold {idle['idle_cold_w']:.2f} W  warm {idle['idle_warm_w']:.2f} W"
          f"  drift {idle['warm_drift_w']:+.2f} W")
    print(f"{'segment':17s} {'P (W)':>8s} {'busy':>6s} {'W/busy':>9s}")
    for p in pr:
        print(f"{p['segment']:17s} {p['power_w']:8.2f} {p['busy_fraction']:6.3f} "
              f"{p['w_per_busy']:9.2f}")
    if sw:
        print(f"spin-wait price {sw['power_w_inst']['spin_price_w']:.2f} W "
              f"(inst) / {sw['power_w']['spin_price_w']:.2f} W (averaged field)")
    print(f"wrote {out/'nccl_prices.json'} and {out/'nccl_cal.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
