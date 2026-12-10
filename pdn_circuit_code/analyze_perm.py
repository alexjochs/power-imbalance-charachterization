#!/usr/bin/env python3
"""Rank-permutation capture: does the per-GPU power offset follow the device or the topological position?

Usage: analyze_perm.py [--out ../results/power_analysis/dsv4pro_perm] [--kernels]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_heavy import resolve_bench_spans
from vstack import plots
from vstack.plots import BLUE, BLUE_150, ORANGE, INK2, MUTED, GRID, BASE
from vstack.traces import PowerTrace

AQUA, YELLOW = "#1baf7a", "#eda100"

PERM = [7, 6, 5, 4, 3, 2, 1, 0]

TOPOLOGY = {0: "island_0_3", 1: "island_0_3", 2: "island_0_3", 3: "island_0_3",
            4: "pcie_only", 5: "pair_5_6", 6: "pair_5_6", 7: "pcie_only"}

RUNS = {
    "perm": "../artifacts/dsv4pro_perm76543210",
    "heavy": "../artifacts/dsv4pro_heavy",
    "light": "../artifacts/dsv4pro_tp8",
}
RATES = {"perm": "../artifacts/nvlink_side/nvlink_rates_perm.csv.gz",
         "heavy": "../artifacts/nvlink_side/nvlink_rates_heavy.csv.gz"}

PAIRS = [("prefill", "heavy", "prefill"), ("prefill", "light", "prefill"),
         ("decode", "heavy", "decode"), ("decode", "light", "decode"),
         ("q90", "heavy", "q150"), ("q90", "light", "q90")]

STEADY_MIN_S = 200.0
STEADY_HEAD_S, STEADY_TAIL_S = 90.0, 20.0


def load_run(rd: str):
    rd = Path(rd)
    tr = PowerTrace.load(rd)
    df = pd.read_csv(rd / "power.csv")
    spans = resolve_bench_spans(rd, tr)
    uuids = (df.sort_values("t_wall").drop_duplicates("gpu")
               .sort_values("gpu")["uuid"].tolist())
    return {"dir": rd, "trace": tr, "df": df, "spans": spans, "uuids": uuids}


def span_bounds(run: dict, tag: str, steady: bool) -> tuple[float, float]:
    a, b = run["spans"][tag]
    if steady and b - a > STEADY_MIN_S:
        return a + STEADY_HEAD_S, b - STEADY_TAIL_S
    return a, b


def span_stats(run: dict, tag: str, steady: bool) -> dict:
    a, b = span_bounds(run, tag, steady)
    w = run["trace"].between(a, b)
    d = run["df"][(run["df"].t_wall >= a) & (run["df"].t_wall <= b)]
    g = d.groupby("gpu")
    return {
        "t0": float(a), "t1": float(b), "n_samples": int(len(w.t)),
        "duration_s": round(float(b - a), 1),
        "steady_trim": bool(steady and (b - a) < run["spans"][tag][1] - run["spans"][tag][0]),
        "stack_mean_w": round(float(w.power.mean()), 1),
        "mad_w": round(float(np.abs(w.deviation()).mean()), 2),
        "per_gpu_mean_w": [round(float(v), 1) for v in w.power.mean(axis=0)],
        "offset_w": [round(float(v), 2) for v in w.deviation().mean(axis=0)],
        "temp_c": [round(float(g["temp_c"].mean()[i]), 1) for i in range(8)],
        "sm_mhz": [round(float(g["sm_mhz"].mean()[i]), 0) for i in range(8)],
    }


def edge_check(run: dict, tag: str) -> dict:
    a, b = run["spans"][tag]
    tr = run["trace"]
    out = {}
    for lbl, tc in (("before_w", a - 15.0), ("after_w", b + 15.0)):
        e = tr.between(tc - 5.0, tc + 5.0)
        out[lbl] = round(float(e.power.mean()), 1) if len(e.t) else None
    return out


def nvlink_flows(rates_csv: str, min_gb: float = 100.0,
                 tol_ppm: float = 100.0) -> dict:
    """Identify the directed NCCL chain from the cumulative byte fingerprints."""
    from itertools import product

    df = pd.read_csv(rates_csv)
    df["tx_gb"] = df.tx_gbps * df.dt_s
    df["rx_gb"] = df.rx_gbps * df.dt_s
    tot = df.groupby(["gpu", "link"])[["tx_gb", "rx_gb"]].sum().reset_index()

    def vec(gpu, col):
        v = tot[(tot.gpu == gpu) & (tot[col] > min_gb)]
        return np.sort(v[col].to_numpy())[::-1]

    gpus = [int(g) for g in sorted(tot.gpu.unique())]
    cands, meta = {}, {}
    for src in gpus:
        tx = vec(src, "tx_gb")
        if tx.size == 0:
            continue
        cs = []
        for dst in gpus:
            rx = vec(dst, "rx_gb")
            if dst == src or rx.size != tx.size:
                continue
            err = float(np.abs(rx - tx).max() / tx.max()) * 1e6
            if err <= tol_ppm:
                cs.append((dst, err))
        if cs:
            cands[src] = cs
            meta[src] = (int(tx.size), float(tx.sum()))

    srcs = sorted(cands)
    solutions = []
    for pick in product(*[[d for d, _ in cands[s]] for s in srcs]):
        if len(set(pick)) != len(pick):
            continue                                  # a receiver fed twice
        m = dict(zip(srcs, pick))
        if any(m.get(d) == s for s, d in m.items()):
            continue                                  # a bidirectional pair
        err = sum(dict(cands[s])[m[s]] for s in srcs)
        solutions.append((err, m))
    solutions.sort(key=lambda x: x[0])

    edges = []
    if solutions:
        err, chosen = solutions[0]
        for s in srcs:
            d = chosen[s]
            edges.append({"src": s, "dst": int(d), "n_links": meta[s][0],
                          "gb": round(meta[s][1], 1),
                          "match_ppm": round(dict(cands[s])[d], 1)})
    runner_up = solutions[1][0] if len(solutions) > 1 else None
    return {"edges": edges, "n_consistent_assignments": len(solutions),
            "best_total_mismatch_ppm": (None if not solutions
                                        else round(solutions[0][0], 1)),
            "runner_up_total_mismatch_ppm": (None if runner_up is None
                                             else round(runner_up, 1)),
            "candidates": {str(s): [int(d) for d, _ in cands[s]] for s in srcs},
            "gpus_with_nvlink_traffic": gpus,
            "gpus_without": [g for g in range(8) if g not in gpus]}


def chain_string(flows: dict) -> str:
    """Render the directed edges as chains, e.g. '0 -> 2 -> 1 -> 3; 5 -> 6'."""
    edges = {e["src"]: e["dst"] for e in flows["edges"]}
    heads = [s for s in edges if s not in edges.values()]
    parts = []
    for h in sorted(heads):
        path, cur = [h], h
        while cur in edges and edges[cur] not in path:
            cur = edges[cur]
            path.append(cur)
        parts.append(" -> ".join(str(p) for p in path))
    return "; ".join(parts)


def nvlink_traffic(rates_csv: str, t0: float, t1: float) -> np.ndarray:
    """Per-GPU aggregate NVLink rate (tx+rx over that GPU's links), GB/s."""
    df = pd.read_csv(rates_csv)
    a = df[(df.t_wall > t0) & (df.t_wall <= t1)]
    agg = a.groupby(["t_wall", "gpu"])[["tx_gbps", "rx_gbps"]].sum().reset_index()
    agg["tot"] = agg.tx_gbps + agg.rx_gbps
    m = agg.groupby("gpu")["tot"].mean()
    return np.array([float(m.get(g, 0.0)) for g in range(8)])


def _r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def hypothesis_test(off_perm: np.ndarray, off_ident: np.ndarray) -> dict:
    """Device vs rank, on one window pair."""
    dev = np.asarray(off_ident, float)          # offset_identity(p)
    rnk = dev[PERM]                             # offset_identity(7-p)
    p = np.asarray(off_perm, float)
    A = np.column_stack([dev, rnk])
    coef, *_ = np.linalg.lstsq(A, p, rcond=None)
    resid = p - A @ coef
    return {
        "r_device": _r(p, dev), "r_rank": _r(p, rnk),
        "rms_device_w": round(float(np.sqrt(((p - dev) ** 2).mean())), 2),
        "rms_rank_w": round(float(np.sqrt(((p - rnk) ** 2).mean())), 2),
        "mae_device_w": round(float(np.abs(p - dev).mean()), 2),
        "mae_rank_w": round(float(np.abs(p - rnk).mean()), 2),
        "rms_of_perm_offsets_w": round(float(np.sqrt((p ** 2).mean())), 2),
        "mix_coef_device": round(float(coef[0]), 3),
        "mix_coef_rank": round(float(coef[1]), 3),
        "mix_resid_rms_w": round(float(np.sqrt((resid ** 2).mean())), 2),
    }


def traffic_model(off: np.ndarray, traffic: np.ndarray) -> dict:
    """offset = slope * traffic + intercept, cross-GPU (8 points, 3 levels)."""
    if traffic.std() == 0:
        return {}
    slope, icept = np.polyfit(traffic, off, 1)
    pred = slope * traffic + icept
    return {"slope_w_per_gbps": round(float(slope), 3),
            "intercept_w": round(float(icept), 2),
            "r": _r(traffic, off),
            "residual_w": [round(float(v), 2) for v in off - pred],
            "residual_rms_w": round(float(np.sqrt(((off - pred) ** 2).mean())), 2)}


def kernel_busy(path: str) -> dict:
    """Per-device NCCL and compute busy time, streamed in chunks."""
    acc, lo, hi, n = {}, np.inf, -np.inf, 0
    for ch in pd.read_csv(path, usecols=["start_ns", "dur_ns", "device", "name"],
                          chunksize=4_000_000):
        n += len(ch)
        lo = min(lo, float(ch.start_ns.min()))
        hi = max(hi, float((ch.start_ns + ch.dur_ns).max()))
        ch["cls"] = np.where(ch.name.str.startswith("ncclDevKernel"), "nccl", "compute")
        for k, v in ch.groupby(["device", "cls"])["dur_ns"].sum().items():
            acc[k] = acc.get(k, 0) + int(v)
    span = (hi - lo) / 1e9
    return {"rows": n, "span_s": round(span, 1),
            "nccl_s": [round(acc.get((d, "nccl"), 0) / 1e9, 2) for d in range(8)],
            "compute_s": [round(acc.get((d, "compute"), 0) / 1e9, 2) for d in range(8)]}


def fig_device_vs_rank(res, out):
    keys = [("prefill", "heavy", "prefill"), ("decode", "heavy", "decode"),
            ("q90", "heavy", "q150")]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6), sharey=True,
                             layout="constrained")
    x = np.arange(8)
    for ax, (tp, ri, ti) in zip(axes, keys):
        c = res["comparisons"][f"perm/{tp}_vs_{ri}/{ti}"]
        p = np.array(c["offset_perm_w"])
        d = np.array(c["offset_identity_device_w"])
        r = np.array(c["offset_identity_rank_w"])
        ax.bar(x - 0.27, p, 0.27, color=BLUE, label="permuted run")
        ax.bar(x, d, 0.27, color=ORANGE, label="identity run, device-aligned")
        ax.bar(x + 0.27, r, 0.27, color=BASE, label="identity run, rank-aligned")
        ax.axhline(0, color=MUTED, lw=0.8)
        h = c["hypothesis"]
        ax.set_title(f"{tp} vs {ti}   r_dev {h['r_device']:+.2f} / "
                     f"r_rank {h['r_rank']:+.2f}", loc="left", fontsize=9.5)
        ax.set_xticks(x); ax.set_xlabel("physical GPU (NVML index)")
    axes[0].set_ylabel("static offset from stack mean (W)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.savefig(out, dpi=200); plt.close(fig)


def fig_nvlink(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.9), layout="constrained")
    ax = axes[0]
    marks = {"perm": ("o", BLUE, "permuted (rank r on GPU 7-r)"),
             "heavy": ("s", ORANGE, "identity (same day)")}
    for run, tag in (("perm", "prefill"), ("heavy", "prefill")):
        n = res["nvlink"][run]["spans"][tag]
        t = np.array(n["traffic_gbps"]); o = np.array(n["offset_w"])
        m, c, lbl = marks[run]
        ax.scatter(t, o, marker=m, s=46, color=c, zorder=3, label=lbl)
        for g in range(8):
            ax.annotate(str(g), (t[g], o[g]), textcoords="offset points",
                        xytext=(5, 3), fontsize=7.5, color=INK2)
        fit = n["traffic_model"]
        xs = np.linspace(0, t.max() * 1.05, 10)
        ax.plot(xs, fit["slope_w_per_gbps"] * xs + fit["intercept_w"],
                color=c, lw=1.0, ls="--", alpha=0.8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("NVLink traffic, tx+rx (GB/s)")
    ax.set_ylabel("static offset (W)")
    ax.set_title("prefill: offset tracks measured traffic, not the part",
                 loc="left", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    x = np.arange(8)
    tp = np.array(res["nvlink"]["perm"]["spans"]["prefill"]["traffic_gbps"])
    th = np.array(res["nvlink"]["heavy"]["spans"]["prefill"]["traffic_gbps"])
    ax.bar(x - 0.2, th, 0.4, color=ORANGE, label="identity: " + res["nvlink"]["heavy"]["chain"])
    ax.bar(x + 0.2, tp, 0.4, color=BLUE, label="permuted: " + res["nvlink"]["perm"]["chain"])
    ax.set_xticks(x); ax.set_xlabel("physical GPU (NVML index)")
    ax.set_ylabel("NVLink traffic (GB/s)")
    for g in (4, 7):
        ax.annotate("no NVLink\npeer", (g, 0.5), ha="center", va="bottom",
                    fontsize=7.5, color=INK2)
    ax.set_title("the mid-chain pair moved, the un-linked pair did not",
                 loc="left", fontsize=9.5)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out, dpi=200); plt.close(fig)


def fig_thermal_idle(res, out):
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8), layout="constrained")
    ax = axes[0]
    for (tag, col, mk) in (("prefill", BLUE, "o"), ("decode", ORANGE, "s"),
                           ("q90", AQUA, "^")):
        t = res["thermal"][tag]
        dP = np.array(t["delta_power_demeaned_w"])
        dT = np.array(t["delta_temp_demeaned_c"])
        ax.scatter(dP, dT, color=col, marker=mk, s=40, zorder=3,
                   label=f"{tag}   r = {t['r_dP_dT_demeaned']:+.2f}")
        for g in range(8):
            ax.annotate(str(g), (dP[g], dT[g]), textcoords="offset points",
                        xytext=(5, 2), fontsize=7, color=INK2)
    ax.axhline(0, color=MUTED, lw=0.8); ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Δ per-GPU power, permuted − identity, common mode removed (W)")
    ax.set_ylabel("Δ per-GPU die temperature (°C)")
    ax.set_title("temperature follows power, at a fixed slot", loc="left", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8)

    ax = axes[1]
    x = np.arange(8)
    for i, (run, col, lbl) in enumerate((("light", BASE, "2026-08-18 identity"),
                                         ("heavy", ORANGE, "2026-08-31 identity"),
                                         ("perm", BLUE, "2026-08-31 permuted"))):
        ax.bar(x + (i - 1) * 0.27, res["idle"][run]["offset_w"], 0.27,
               color=col, label=lbl)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x); ax.set_xlabel("physical GPU (NVML index)")
    ax.set_ylabel("idle offset from stack mean (W)")
    ax.set_title("the device term, measured at idle: ±2 W", loc="left", fontsize=9.5)
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(out, dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results/power_analysis/dsv4pro_perm")
    ap.add_argument("--kernels", action="store_true",
                    help="also stream the q90 kernel logs (23-31 M rows each)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = {k: load_run(v) for k, v in RUNS.items()}
    res = {"generated": datetime.now().isoformat(timespec="seconds"),
           "permutation": {"cuda_visible_devices": "7,6,5,4,3,2,1,0",
                           "rank_of_physical": PERM,
                           "note": "an involution: physical p ran rank 7-p"},
           "topology": {str(k): v for k, v in TOPOLOGY.items()}}

    ref = runs["heavy"]["uuids"]
    res["uuid_check"] = {
        "reference_run": "heavy",
        "uuids": ref,
        "match": {k: (v["uuids"] == ref) for k, v in runs.items()},
    }
    res["runs"] = {}
    for k, r in runs.items():
        res["runs"][k] = {
            "dir": str(r["dir"]),
            "n_samples": int(len(r["trace"].t)),
            "duration_s": round(float(r["trace"].t[-1] - r["trace"].t[0]), 1),
            "nsys_windows": {t: [round(a, 1), round(b, 1)]
                             for t, (a, b) in sorted(r["trace"].windows.items())},
            "bench_spans_reconstructed": {t: [round(a, 1), round(b, 1)]
                                          for t, (a, b) in sorted(r["spans"].items())},
            "edge_check_idle_w": {t: edge_check(r, t) for t in sorted(r["spans"])},
        }

    res["spans"] = {}
    for k, r in runs.items():
        res["spans"][k] = {}
        for tag in sorted(r["spans"]):
            res["spans"][k][f"{tag}_bench"] = span_stats(r, tag, steady=False)
            st = span_stats(r, tag, steady=True)
            if st["steady_trim"]:
                res["spans"][k][f"{tag}_steady"] = st

    res["comparisons"] = {}
    pooled = {"perm": [], "device": [], "rank": []}
    pooled_heavy = {"perm": [], "device": [], "rank": []}
    for tp, ri, ti in PAIRS:
        sp = span_stats(runs["perm"], tp, steady=True)
        si = span_stats(runs[ri], ti, steady=True)
        p = np.array(sp["offset_w"]); d = np.array(si["offset_w"])
        key = f"perm/{tp}_vs_{ri}/{ti}"
        res["comparisons"][key] = {
            "perm_span": [sp["t0"], sp["t1"]], "identity_span": [si["t0"], si["t1"]],
            "perm_mean_w": sp["stack_mean_w"], "identity_mean_w": si["stack_mean_w"],
            "operating_point_gap_w": round(sp["stack_mean_w"] - si["stack_mean_w"], 1),
            "perm_mad_w": sp["mad_w"], "identity_mad_w": si["mad_w"],
            "offset_perm_w": [round(float(v), 2) for v in p],
            "offset_identity_device_w": [round(float(v), 2) for v in d],
            "offset_identity_rank_w": [round(float(v), 2) for v in d[PERM]],
            "hypothesis": hypothesis_test(p, d),
        }
        pooled["perm"].append(p); pooled["device"].append(d); pooled["rank"].append(d[PERM])
        if ri == "heavy":
            pooled_heavy["perm"].append(p)
            pooled_heavy["device"].append(d)
            pooled_heavy["rank"].append(d[PERM])
    for name, acc in (("all_pairs", pooled), ("same_day_only", pooled_heavy)):
        P, D, R = (np.concatenate(acc[k]) for k in ("perm", "device", "rank"))
        A = np.column_stack([D, R])
        coef, *_ = np.linalg.lstsq(A, P, rcond=None)
        res.setdefault("pooled", {})[name] = {
            "n_points": int(P.size),
            "r_device": _r(P, D), "r_rank": _r(P, R),
            "rms_device_w": round(float(np.sqrt(((P - D) ** 2).mean())), 2),
            "rms_rank_w": round(float(np.sqrt(((P - R) ** 2).mean())), 2),
            "rms_of_perm_offsets_w": round(float(np.sqrt((P ** 2).mean())), 2),
            "mix_coef_device": round(float(coef[0]), 3),
            "mix_coef_rank": round(float(coef[1]), 3),
            "mix_resid_rms_w": round(float(np.sqrt(((P - A @ coef) ** 2).mean())), 2),
        }

    res["nvlink"] = {}
    for run, rates in RATES.items():
        flows = nvlink_flows(rates)
        entry = {"rates": rates, "flows": flows["edges"],
                 "chain": chain_string(flows),
                 "n_consistent_assignments": flows["n_consistent_assignments"],
                 "best_total_mismatch_ppm": flows["best_total_mismatch_ppm"],
                 "runner_up_total_mismatch_ppm": flows["runner_up_total_mismatch_ppm"],
                 "edge_candidates": flows["candidates"],
                 "gpus_without_nvlink_traffic": flows["gpus_without"], "spans": {}}
        for tag in sorted(runs[run]["spans"]):
            a, b = span_bounds(runs[run], tag, steady=True)
            traf = nvlink_traffic(rates, a, b)
            off = np.array(span_stats(runs[run], tag, steady=True)["offset_w"])
            tiers = {}
            for lvl in sorted(set(np.round(traf, 1))):
                ix = [i for i, v in enumerate(np.round(traf, 1)) if v == lvl]
                tiers[f"{lvl:g}"] = {"gpus": ix,
                                     "mean_offset_w": round(float(off[ix].mean()), 2)}
            entry["spans"][tag] = {
                "traffic_gbps": [round(float(v), 2) for v in traf],
                "offset_w": [round(float(v), 2) for v in off],
                "tiers": tiers,
                "traffic_model": traffic_model(off, traf),
            }
        res["nvlink"][run] = entry

    # which physical GPUs changed traffic tier when the ranks moved
    tp_, th_ = (np.array(res["nvlink"][r]["spans"]["prefill"]["traffic_gbps"])
                for r in ("perm", "heavy"))
    def _tier(v):
        lv = sorted(set(np.round(v, 1)))
        return [lv.index(round(float(x), 1)) for x in v]
    res["tier_change"] = {
        "identity_tier": _tier(th_), "perm_tier": _tier(tp_),
        "changed_gpus": [g for g in range(8) if _tier(th_)[g] != _tier(tp_)[g]],
        "unchanged_gpus": [g for g in range(8) if _tier(th_)[g] == _tier(tp_)[g]],
        "offset_change_w": {
            str(g): round(res["comparisons"]["perm/prefill_vs_heavy/prefill"]
                          ["offset_perm_w"][g]
                          - res["comparisons"]["perm/prefill_vs_heavy/prefill"]
                          ["offset_identity_device_w"][g], 2) for g in range(8)},
    }

    res["traffic_residual"] = {}
    for tp, ti in (("prefill", "prefill"), ("decode", "decode"), ("q90", "q150")):
        sp = res["nvlink"]["perm"]["spans"][tp]
        sh = res["nvlink"]["heavy"]["spans"][ti]
        rp = np.array(sp["traffic_model"]["residual_w"])
        rh = np.array(sh["traffic_model"]["residual_w"])
        op, oh = np.array(sp["offset_w"]), np.array(sh["offset_w"])
        res["traffic_residual"][f"{tp}_vs_{ti}"] = {
            "residual_perm_w": [round(float(v), 2) for v in rp],
            "residual_identity_w": [round(float(v), 2) for v in rh],
            "r_device": _r(rp, rh), "r_rank": _r(rp, rh[PERM]),
            "rms_perm_w": round(float(np.sqrt((rp ** 2).mean())), 2),
            "rms_identity_w": round(float(np.sqrt((rh ** 2).mean())), 2),
            # share of the offset's variance the traffic term takes, per run
            "traffic_var_share_perm": round(float(1 - rp.var() / op.var()), 3),
            "traffic_var_share_identity": round(float(1 - rh.var() / oh.var()), 3),
        }

    res["light_vs_topology"] = {}
    for tl, ti in (("prefill", "prefill"), ("decode", "decode"), ("q90", "q150")):
        traf = np.array(res["nvlink"]["heavy"]["spans"][ti]["traffic_gbps"])
        off = np.array(span_stats(runs["light"], tl, steady=True)["offset_w"])
        tm = traffic_model(off, traf)
        res["light_vs_topology"][tl] = {
            "assumed_traffic_gbps": [round(float(v), 2) for v in traf],
            "offset_w": [round(float(v), 2) for v in off], **tm}

    res["thermal"] = {}
    for tp, ti in (("prefill", "prefill"), ("decode", "decode"), ("q90", "q150")):
        sp = span_stats(runs["perm"], tp, steady=True)
        sh = span_stats(runs["heavy"], ti, steady=True)
        dP = np.array(sp["per_gpu_mean_w"]) - np.array(sh["per_gpu_mean_w"])
        dT = np.array(sp["temp_c"]) - np.array(sh["temp_c"])
        dPc, dTc = dP - dP.mean(), dT - dT.mean()
        Tp = np.array(sp["temp_c"]) - np.mean(sp["temp_c"])
        Th = np.array(sh["temp_c"]) - np.mean(sh["temp_c"])
        res["thermal"][tp] = {
            "identity_tag": ti,
            "delta_power_w": [round(float(v), 1) for v in dP],
            "delta_temp_c": [round(float(v), 2) for v in dT],
            "r_dP_dT": _r(dP, dT),
            "slope_c_per_w": round(float(np.polyfit(dP, dT, 1)[0]), 4),
            "delta_power_demeaned_w": [round(float(v), 2) for v in dPc],
            "delta_temp_demeaned_c": [round(float(v), 2) for v in dTc],
            "r_dP_dT_demeaned": _r(dPc, dTc),
            "slope_demeaned_c_per_w": round(float(np.polyfit(dPc, dTc, 1)[0]), 4),
            "temp_offset_perm_c": [round(float(v), 2) for v in Tp],
            "temp_offset_identity_c": [round(float(v), 2) for v in Th],
            "r_temp_offset_device": _r(Tp, Th),
            "r_temp_offset_rank": _r(Tp, Th[PERM]),
            "sm_mhz_spread": round(float(max(sp["sm_mhz"]) - min(sp["sm_mhz"])), 1),
        }

    res["idle"] = {}
    for k, r in runs.items():
        t0 = r["trace"].t[0]
        w = r["trace"].between(t0, t0 + 60.0)
        d = r["df"][(r["df"].t_wall >= t0) & (r["df"].t_wall <= t0 + 60.0)]
        res["idle"][k] = {
            "window_s": 60.0,
            "stack_mean_w": round(float(w.power.mean()), 2),
            "per_gpu_w": [round(float(v), 2) for v in w.power.mean(axis=0)],
            "offset_w": [round(float(v), 2) for v in w.deviation().mean(axis=0)],
            "temp_c": [round(float(d.groupby("gpu")["temp_c"].mean()[i]), 1)
                       for i in range(8)],
        }
    ip = np.array(res["idle"]["perm"]["offset_w"])
    ih = np.array(res["idle"]["heavy"]["offset_w"])
    il = np.array(res["idle"]["light"]["offset_w"])
    res["idle"]["reproducibility"] = {
        "r_perm_vs_heavy": _r(ip, ih), "r_perm_vs_light": _r(ip, il),
        "rms_perm_minus_heavy_w": round(float(np.sqrt(((ip - ih) ** 2).mean())), 2),
        "span_w": round(float(ip.max() - ip.min()), 2),
    }
    for tp, ti in (("prefill", "prefill"), ("decode", "decode"), ("q90", "q150")):
        o = np.array(span_stats(runs["perm"], tp, steady=True)["offset_w"])
        traf = np.array(res["nvlink"]["perm"]["spans"][tp]["traffic_gbps"])
        rp = np.array(res["traffic_residual"][f"{tp}_vs_{ti}"]["residual_perm_w"])
        res["idle"].setdefault("vs_loaded_offset", {})[tp] = {
            "r_vs_full_offset": _r(ip, o),
            "slope_loaded_per_idle": round(float(np.polyfit(ip, o, 1)[0]), 2),
            "r_vs_traffic_residual": _r(ip, rp),
            "r_idle_vs_traffic": _r(ip, traf),
        }

    if args.kernels:
        res["kernel_check"] = {}
        for k, path in (("perm", "../artifacts/dsv4pro_perm76543210/"
                                 "kernels_dsv4pro_perm76543210_q90.csv.gz"),
                        ("light", "../artifacts/dsv4pro_tp8/"
                                  "kernels_dsv4pro_tp8_q90.csv.gz")):
            kb = kernel_busy(path)
            for col in ("nccl_s", "compute_s"):
                v = np.array(kb[col])
                kb[f"{col}_spread_pct"] = round(100.0 * (v.max() - v.min()) / v.mean(), 2)
            res["kernel_check"][k] = kb

    (out / "perm_analysis.json").write_text(json.dumps(res, indent=1))

    fig_device_vs_rank(res, out / "offset_device_vs_rank.png")
    fig_nvlink(res, out / "offset_vs_nvlink.png")
    fig_thermal_idle(res, out / "thermal_and_idle.png")

    line = "=" * 78
    print(line)
    print("DATA QUALITY")
    print(line)
    print(f"UUID order identical to the heavy run: "
          f"{ {k: v for k, v in res['uuid_check']['match'].items()} }")
    for k in ("perm", "heavy", "light"):
        r = res["runs"][k]
        print(f"{k:6s} {r['n_samples']:6d} samples over {r['duration_s']:.0f} s; "
              f"spans " + ", ".join(f"{t} {b - a:.0f} s"
                                    for t, (a, b) in r["bench_spans_reconstructed"].items()))
        print("       idle either side of each span (W): " +
              "  ".join(f"{t}: {v['before_w']}/{v['after_w']}"
                        for t, v in r["edge_check_idle_w"].items()))

    print("\n" + line)
    print("PER-GPU STATIC OFFSET (W from stack mean), steady reconstructed spans")
    print(line)
    print(f"{'run/span':<22}{'W/GPU':>7}{'MAD':>6}   " + "".join(f"{g:>7}" for g in range(8)))
    for k in ("perm", "heavy", "light"):
        for tag, s in res["spans"][k].items():
            if not tag.endswith("_steady") and f"{tag[:-6]}_steady" in res["spans"][k]:
                continue
            print(f"{k + '/' + tag:<22}{s['stack_mean_w']:>7.1f}{s['mad_w']:>6.2f}   "
                  + "".join(f"{v:>+7.2f}" for v in s["offset_w"]))

    print("\n" + line)
    print("DEVICE vs RANK")
    print(line)
    print(f"{'comparison':<34}{'r_dev':>7}{'r_rank':>8}{'rms_dev':>9}{'rms_rank':>10}"
          f"{'a_dev':>8}{'b_rank':>8}")
    for key, c in res["comparisons"].items():
        h = c["hypothesis"]
        print(f"{key:<34}{h['r_device']:>+7.3f}{h['r_rank']:>+8.3f}"
              f"{h['rms_device_w']:>9.2f}{h['rms_rank_w']:>10.2f}"
              f"{h['mix_coef_device']:>+8.2f}{h['mix_coef_rank']:>+8.2f}")
    for name, p in res["pooled"].items():
        print(f"{'POOLED ' + name:<34}{p['r_device']:>+7.3f}{p['r_rank']:>+8.3f}"
              f"{p['rms_device_w']:>9.2f}{p['rms_rank_w']:>10.2f}"
              f"{p['mix_coef_device']:>+8.2f}{p['mix_coef_rank']:>+8.2f}"
              f"   (offsets themselves rms {p['rms_of_perm_offsets_w']:.2f} W)")

    print("\n" + line)
    print("NVLINK: the directed NCCL chain and the traffic tiers")
    print(line)
    for run in ("heavy", "perm"):
        n = res["nvlink"][run]
        print(f"{run:6s} chain {n['chain']}   (no NVLink traffic: "
              f"{n['gpus_without_nvlink_traffic']}; {n['n_consistent_assignments']} "
              f"consistent edge assignments, chosen one mismatches by "
              f"{n['best_total_mismatch_ppm']} ppm against "
              f"{n['runner_up_total_mismatch_ppm']} ppm for the next)")
        for e in n["flows"]:
            print(f"        {e['src']} -> {e['dst']}  {e['n_links']} links, "
                  f"{e['gb']:.0f} GB, fingerprint match {e['match_ppm']:.1f} ppm")
        for tag, s in n["spans"].items():
            tm = s["traffic_model"]
            print(f"   {tag:<9} GB/s " + " ".join(f"{v:6.2f}" for v in s["traffic_gbps"]))
            print(f"   {'':<9} off  " + " ".join(f"{v:+6.2f}" for v in s["offset_w"])
                  + f"   slope {tm['slope_w_per_gbps']:.3f} W/(GB/s), r {tm['r']:+.3f}, "
                    f"resid rms {tm['residual_rms_w']:.2f} W")

    tc = res["tier_change"]
    print(f"   tier by GPU, identity {tc['identity_tier']} -> permuted {tc['perm_tier']}; "
          f"changed {tc['changed_gpus']}, unchanged {tc['unchanged_gpus']}")
    print("   prefill offset change (permuted - identity), W: "
          + " ".join(f"{k}:{v:+.1f}" for k, v in tc["offset_change_w"].items()))

    print("\n" + line)
    print("RESIDUAL AFTER THE TRAFFIC TERM")
    print(line)
    for k, v in res["traffic_residual"].items():
        print(f"{k:<20} rms perm {v['rms_perm_w']:.2f} W, identity {v['rms_identity_w']:.2f} W;"
              f"  r_device {v['r_device']:+.3f}  r_rank {v['r_rank']:+.3f};"
              f"  traffic explains {100 * v['traffic_var_share_perm']:.0f} % / "
              f"{100 * v['traffic_var_share_identity']:.0f} % of offset variance")
        print(f"{'':<20} perm     " + " ".join(f"{x:+6.2f}" for x in v["residual_perm_w"]))
        print(f"{'':<20} identity " + " ".join(f"{x:+6.2f}" for x in v["residual_identity_w"]))

    print("\n" + line)
    print("THE 2026-08-18 CAPTURE SCORED AGAINST THE SAME TRAFFIC VECTOR (no counter log)")
    print(line)
    for k, v in res["light_vs_topology"].items():
        print(f"light/{k:<9} r {v['r']:+.3f}, slope {v['slope_w_per_gbps']:.3f} W/(GB/s), "
              f"resid rms {v['residual_rms_w']:.2f} W")
        print(f"{'':<15} resid " + " ".join(f"{x:+6.2f}" for x in v["residual_w"]))

    print("\n" + line)
    print("THERMAL: does temperature lead or follow?")
    print(line)
    for tag, t in res["thermal"].items():
        print(f"{tag} vs heavy/{t['identity_tag']}: r(dP,dT) = {t['r_dP_dT']:+.3f}, "
              f"{t['slope_c_per_w']:.4f} C/W; common mode removed "
              f"r = {t['r_dP_dT_demeaned']:+.3f}, {t['slope_demeaned_c_per_w']:.4f} C/W; "
              f"SM clock spread {t['sm_mhz_spread']:.0f} MHz")
        print("   dP  " + " ".join(f"{v:+6.1f}" for v in t["delta_power_w"]))
        print("   dT  " + " ".join(f"{v:+6.2f}" for v in t["delta_temp_c"]))
        print("   dP* " + " ".join(f"{v:+6.2f}" for v in t["delta_power_demeaned_w"]))
        print("   dT* " + " ".join(f"{v:+6.2f}" for v in t["delta_temp_demeaned_c"]))
        print(f"   temp offsets: r_device {t['r_temp_offset_device']:+.3f}, "
              f"r_rank {t['r_temp_offset_rank']:+.3f}")

    print("\n" + line)
    print("IDLE FLOOR (the device term)")
    print(line)
    for k in ("light", "heavy", "perm"):
        i = res["idle"][k]
        print(f"{k:6s} {i['stack_mean_w']:6.2f} W   "
              + " ".join(f"{v:+5.2f}" for v in i["offset_w"]))
    rp = res["idle"]["reproducibility"]
    print(f"   perm vs heavy r = {rp['r_perm_vs_heavy']:+.3f} "
          f"(rms diff {rp['rms_perm_minus_heavy_w']:.2f} W); "
          f"perm vs light r = {rp['r_perm_vs_light']:+.3f}; span {rp['span_w']:.2f} W")
    for tag, v in res["idle"]["vs_loaded_offset"].items():
        print(f"   {tag}: idle vs loaded offset r = {v['r_vs_full_offset']:+.3f} "
              f"(slope {v['slope_loaded_per_idle']:.2f} W per idle W); "
              f"idle vs traffic residual r = {v['r_vs_traffic_residual']:+.3f}; "
              f"idle vs traffic r = {v['r_idle_vs_traffic']:+.3f}")

    if args.kernels:
        print("\n" + line)
        print("KERNEL LOG (q90): is the work itself divergent?")
        print(line)
        for k, kb in res["kernel_check"].items():
            print(f"{k:6s} {kb['rows']} rows over {kb['span_s']} s")
            print("   nccl_s    " + " ".join(f"{v:7.2f}" for v in kb["nccl_s"])
                  + f"   spread {kb['nccl_s_spread_pct']:.2f} %")
            print("   compute_s " + " ".join(f"{v:7.2f}" for v in kb["compute_s"])
                  + f"   spread {kb['compute_s_spread_pct']:.2f} %")

    print(f"\nwrote {out}/perm_analysis.json and three figures")
    return res


if __name__ == "__main__":
    main()
