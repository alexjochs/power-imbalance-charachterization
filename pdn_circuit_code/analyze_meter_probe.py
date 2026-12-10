#!/usr/bin/env python3
"""Meter and counter probe at the millisecond scale (traces/probe_meter*).

Usage: analyze_meter_probe.py RUN_DIR [--out OUT_DIR] [--gpm-tag LABEL]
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

RAW = ["sms_active", "sm_issue", "tensor_active", "dram_read_bandwidth", "dram_write_bandwidth",
       "gpc_clock_frequency", "pcie_rx_throughput", "pcie_tx_throughput"]
F_REF_MHZ = 1785.0
L_GRID = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1]
D_GRID = np.arange(0.0, 0.061, 0.0025)


def feats(gm: GpuMetrics, j: int, clock_scale: bool = True) -> dict[str, np.ndarray]:
    m = {k: np.nan_to_num(v[:, j]) for k, v in gm.metrics.items()}
    s = (m["gpc_clock_frequency"] / 1e6 / F_REF_MHZ) if clock_scale else 1.0
    return {"sms_active": m["sms_active"] * s, "sm_issue": m["sm_issue"] * s,
            "tensor_active": m["tensor_active"] * s,
            "dram_rw": m["dram_read_bandwidth"] + m["dram_write_bandwidth"],
            "pcie_rxtx": m.get("pcie_rx_throughput", 0 * s) + m.get("pcie_tx_throughput", 0 * s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-clock-scale", action="store_true")
    a = ap.parse_args()
    run = Path(a.run_dir)
    out = Path(a.out) if a.out else Path("../results/power_analysis") / run.name
    out.mkdir(parents=True, exist_ok=True)
    segs_files = sorted(run.glob("segments*.json"))
    segs = {}
    for sf in segs_files:
        d = json.load(open(sf))
        tag = sf.stem.replace("segments_", "") if sf.stem != "segments" else "run"
        for s in d["segments"]:
            segs[f"{tag}:{s['name']}"] = s
    gcsv = sorted(run.glob("gpumetrics_*.csv.gz"))[0]
    gm = GpuMetrics.load(gcsv, cols=RAW)
    p20 = pd.read_csv(run / "power.csv")
    nvml_by_uuid = {v: k for k, v in p20.groupby("gpu").uuid.first().to_dict().items()}
    res = {"run": str(run), "gpus": {}}
    F = ["sms_active", "sm_issue", "tensor_active", "dram_rw", "pcie_rxtx"]
    for j, u in enumerate(gm.uuids):
        g = nvml_by_uuid.get(u)
        chg = run / f"power_fast_changes_g{g}.csv.gz"
        if g is None or not chg.exists():
            continue
        X = feats(gm, j, not a.no_clock_scale)
        t = gm.t
        # --- 2. prices from 1 s bins of the 20 Hz average field, whole run
        w = p20[(p20.gpu == g) & (p20.t_wall >= t[0] + 2) & (p20.t_wall < t[-1] - 2)]
        tb = np.floor(w.t_wall.to_numpy()).astype(np.int64)
        y = w.groupby(tb).power_w.mean()
        kb = np.floor(t).astype(np.int64)
        rows = []
        for b in y.index:
            m = kb == b
            rows.append([X[f][m].mean() for f in F] + [1.0])
        A = np.array(rows)
        coef = nnls(A, y.to_numpy())
        resid = A @ coef - y.to_numpy()
        prices = dict(zip(F + ["intercept"], map(float, coef)))
        print(f"gpu {g}: prices (W per %-point at {F_REF_MHZ:.0f} MHz) "
              f"{ {k: round(v, 2) for k, v in prices.items()} }; 1 s-bin fit MAE {np.abs(resid).mean():.1f} W over {len(y)} bins")
        pw = np.column_stack([X[f] for f in F] + [np.ones(len(t))]) @ coef
        cs = np.concatenate([[0.0], np.cumsum(pw)])
        fs = gm.fs

        # --- 1. cadence
        d = pd.read_csv(chg)
        d["dt_ms"] = d.t_call.diff() * 1e3
        main = d[d.dt_ms > 50]
        corr = d[d.dt_ms < 8]
        print(f"   value changes {len(d)}: main updates every {main.dt_ms.median():.1f} ms "
              f"(p10 {main.dt_ms.quantile(.1):.1f}, p90 {main.dt_ms.quantile(.9):.1f}); "
              f"{len(corr)} corrections {corr.dt_ms.median():.1f} ms after a main update")
        vals = d.copy()
        keep = np.ones(len(vals), bool)
        keep[:-1] = ~(vals.dt_ms.to_numpy()[1:] < 8)         # drop a main update that gets corrected
        vals = vals[keep]

        def model_at(tc, L, D):
            n = max(1, int(round(L * fs)))
            i1 = np.clip(np.searchsorted(t, tc - D), n, len(t))
            return (cs[i1] - cs[i1 - n]) / n

        # --- 3. (L, D) scan on the non-periodic segments
        sel = [k for k in segs if ("mix" in k or "sq_" in k or "burst" in k)]
        def rows_in(keys):
            tc, yy = [], []
            for k in keys:
                s = segs[k]
                m = (vals.t_call >= s["t_start"] + 0.5) & (vals.t_call < s["t_stop"] - 0.2)
                tc.append(vals.t_call.to_numpy()[m]); yy.append(vals.p_inst_w.to_numpy()[m])
            return np.concatenate(tc), np.concatenate(yy)
        tc, yy = rows_in(sel)
        best = None
        for L in L_GRID:
            for D in D_GRID:
                mdl = model_at(tc, L, D)
                r = np.corrcoef(mdl, yy)[0, 1]
                if best is None or r > best[0]:
                    best = (float(r), L, float(D))
        r_all, L, D = best
        mdl = model_at(tc, L, D)
        print(f"   field model: window L = {L*1e3:.0f} ms ending D = {D*1e3:.1f} ms before the value appears; "
              f"pooled r = {r_all:.3f}, MAE {np.mean(np.abs(mdl - yy)):.1f} W over {len(yy)} values (sd {yy.std():.0f} W)")
        # r as a function of L at the best D, to show how sharp the window is
        prof = {f"{Lx*1e3:g}": float(np.corrcoef(model_at(tc, Lx, D), yy)[0, 1]) for Lx in L_GRID}
        print("   r vs L (ms):", {k: round(v, 3) for k, v in prof.items()})

        # --- 4. every segment reading by reading with (L, D)
        per = {}
        for k, s in segs.items():
            m = (vals.t_call >= s["t_start"] + 0.5) & (vals.t_call < s["t_stop"] - 0.2)
            if m.sum() < 10:
                continue
            tcs, ys = vals.t_call.to_numpy()[m], vals.p_inst_w.to_numpy()[m]
            md = model_at(tcs, L, D)
            per[k] = {"n": int(m.sum()), "r": float(np.corrcoef(md, ys)[0, 1]) if ys.std() > 1 else None,
                      "mae_w": float(np.mean(np.abs(md - ys))), "bias_w": float(np.mean(md - ys)),
                      "sd_meas_w": float(ys.std()), "sd_model_w": float(md.std())}
        for k, v in per.items():
            print(f"     {k:22s} n={v['n']:4d} r={'  n/a' if v['r'] is None else f'{v['r']:.3f}'} "
                  f"MAE {v['mae_w']:5.1f} bias {v['bias_w']:+6.1f} sd meas/model {v['sd_meas_w']:5.1f}/{v['sd_model_w']:5.1f} W")
        res["gpus"][int(g)] = {"uuid": u, "prices": prices, "fit_mae_1s_w": float(np.abs(resid).mean()),
                               "cadence_ms": {"main_median": float(main.dt_ms.median()),
                                              "main_p10": float(main.dt_ms.quantile(.1)),
                                              "main_p90": float(main.dt_ms.quantile(.9)),
                                              "correction_after_ms": float(corr.dt_ms.median()) if len(corr) else None,
                                              "n_changes": int(len(d))},
                               "field_model": {"L_s": L, "D_s": D, "r_pooled": r_all,
                                               "mae_w": float(np.mean(np.abs(mdl - yy))), "n": int(len(yy)),
                                               "r_vs_L_ms": prof},
                               "segments": per}
    json.dump(res, open(out / "meter_probe.json", "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
