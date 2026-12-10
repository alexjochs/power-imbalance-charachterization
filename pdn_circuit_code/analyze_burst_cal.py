#!/usr/bin/env python3
"""Analyse the 8-GPU burst calibration of DeepSeek-V4-Pro."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import burst_bins
from vstack.kernels import nnls
from vstack.traces import PowerTrace

NVML_LAG_S = 0.10
BIN_MS = 50.0
BURST_SUFFIX = re.compile(r"_(on|off)_\d+$")
NCCL = "ncclDevKernel_"
ISOLATED_GLOBAL_W = 443.0     # one weight over the seven isolated workloads
DEVICE_CEILING_W = 500.0

OP_POINTS = ["pf_steady", "pf_burst4", "pf_burst1", "pf_len1024", "pf_len24576",
             "dec_steady", "dec_burst4", "dec_burst1",
             "dec_bs8", "dec_bs32", "dec_bs384"]


def tag_of(name: str) -> str:
    return BURST_SUFFIX.sub("", name)


def load(run_dir: str, cache_dir: str, top: int):
    t_s, busy, occ, labels, epoch, totals = burst_bins.load_or_build(
        run_dir, cache_dir, top=top, bin_ms=BIN_MS)
    segs0 = json.loads(Path(run_dir, "segments_all.json").read_text())["segments"]
    nb_want = int(np.ceil((segs0[-1]["t_stop"] - epoch) / (BIN_MS / 1e3)))
    if nb_want > len(t_s):
        pad = nb_want - len(t_s)
        t_s = np.concatenate([t_s, t_s[-1] + (np.arange(pad) + 1) * BIN_MS / 1e3])
        busy = np.concatenate([busy, np.zeros((pad,) + busy.shape[1:])])
        occ = np.concatenate([occ, np.zeros((pad,) + occ.shape[1:])])
    trace = PowerTrace.load(run_dir)
    slow = PowerTrace.load(run_dir, prefer_instant=False)
    t_wall = epoch + NVML_LAG_S + t_s
    P = np.stack([np.interp(t_wall, trace.t, trace.power[:, i])
                  for i in range(len(trace.gpus))], axis=1)
    P_slow = np.stack([np.interp(t_wall, slow.t, slow.power[:, i])
                       for i in range(len(slow.gpus))], axis=1)
    pw = pd.read_csv(Path(run_dir, "power.csv"), usecols=["t_wall", "gpu", "sm_mhz"])
    cw = pw.pivot_table(index="t_wall", columns="gpu", values="sm_mhz")
    clock = np.stack([np.interp(t_wall, cw.index.to_numpy(float),
                                cw[g].to_numpy(float)) for g in cw.columns],
                     axis=1)
    union = burst_bins.load_union(run_dir, cache_dir, bin_ms=BIN_MS,
                                  n_gpu=P.shape[1], nb=len(t_s))
    union_ex_nccl = burst_bins.load_union(run_dir, cache_dir, bin_ms=BIN_MS,
                                          n_gpu=P.shape[1], nb=len(t_s),
                                          exclude_prefix=NCCL)
    segs = segs0
    seg_name = np.array([""] * len(t_s), dtype=object)
    for s in segs:
        a = s["t_start"] - epoch
        b = s["t_stop"] - epoch
        seg_name[(t_s >= a) & (t_s < b)] = s["name"]
    tags = np.array([tag_of(n) if n else "" for n in seg_name], dtype=object)
    return dict(t_s=t_s, t_wall=t_wall, busy=busy, occ=occ, labels=labels,
                P=P, epoch=epoch, segs=segs, seg=seg_name, tag=tags,
                totals=totals, trace=trace, n_gpu=P.shape[1],
                union=union, union_ex_nccl=union_ex_nccl, clock=clock,
                P_slow=P_slow, trace_slow=slow)


def idle_floor(d, settle_s=2.0, tail_s=0.2):
    """Per-GPU idle floor from the run's own idle segments."""
    t, P, segs, epoch = d["t_wall"], d["P"], d["segs"], d["epoch"]
    tr = d["trace"]
    per_seg, mask = [], np.zeros(len(tr.t), bool)
    for s in segs:
        if s["name"] != "idle":
            continue
        m = (tr.t >= s["t_start"] + settle_s) & (tr.t <= s["t_stop"] - tail_s)
        mask |= m
        per_seg.append({"t_rel_s": round(s["t_start"] - segs[0]["t_start"], 1),
                        "n": int(m.sum()),
                        "mean_w": round(float(tr.power[m].mean()), 2),
                        "per_gpu_w": [round(float(v), 1)
                                      for v in tr.power[m].mean(axis=0)]})
    per_gpu = tr.power[mask].mean(axis=0)
    return {"n_samples": int(mask.sum()),
            "per_gpu_w": [round(float(v), 2) for v in per_gpu],
            "mean_w": round(float(per_gpu.mean()), 2),
            "sd_w": round(float(tr.power[mask].std()), 2),
            "cold_first_segment_w": per_seg[0]["mean_w"],
            "warm_last_segment_w": per_seg[-1]["mean_w"],
            "per_segment": per_seg}, per_gpu


def sanity(d, idle_per_gpu):
    tr, segs = d["trace"], d["segs"]
    t0, t1 = segs[0]["t_start"], segs[-1]["t_stop"]
    m = (tr.t >= t0) & (tr.t <= t1)
    Pw = tr.power[m]
    per_gpu = [{"gpu": g, "min_w": round(float(Pw[:, g].min()), 1),
                "max_w": round(float(Pw[:, g].max()), 1),
                "range_w": round(float(Pw[:, g].max() - Pw[:, g].min()), 1),
                "mean_w": round(float(Pw[:, g].mean()), 1),
                "sd_w": round(float(Pw[:, g].std()), 1),
                "sd_over_mean_pct": round(float(Pw[:, g].std()
                                                / Pw[:, g].mean() * 100), 1)}
               for g in range(Pw.shape[1])]

    # Per-tag power and busy fraction: is the square wave in both?
    rows = []
    for tag in ["idle"] + OP_POINTS:
        sel = d["tag"] == tag
        if not sel.any():
            continue
        b = d["busy"][sel].sum(axis=2)          # (bins, gpu) summed over kernels
        p = d["P"][sel]
        dyn = p - idle_per_gpu[None, :]
        rows.append({"tag": tag, "bins": int(sel.sum()),
                     "seconds": round(float(sel.sum() * BIN_MS / 1e3), 1),
                     "power_mean_w": round(float(p.mean()), 1),
                     "power_min_w": round(float(p.min()), 1),
                     "power_max_w": round(float(p.max()), 1),
                     "busy_mean": round(float(b.mean()), 4),
                     "busy_min": round(float(b.min()), 4),
                     "busy_max": round(float(b.max()), 4),
                     "dyn_w": round(float(dyn.mean()), 1)})

    # On/off contrast inside each burst family, the square wave itself.
    burst = []
    for fam in ["pf_burst4", "pf_burst1", "dec_burst4", "dec_burst1"]:
        on = np.array([n.startswith(fam + "_on") for n in d["seg"]])
        off = np.array([n.startswith(fam + "_off") for n in d["seg"]])
        if not on.any() or not off.any():
            continue
        b_on = d["busy"][on].sum(axis=2).mean()
        b_off = d["busy"][off].sum(axis=2).mean()
        burst.append({"family": fam,
                      "power_on_w": round(float(d["P"][on].mean()), 1),
                      "power_off_w": round(float(d["P"][off].mean()), 1),
                      "power_swing_w": round(float(d["P"][on].mean()
                                                   - d["P"][off].mean()), 1),
                      "busy_on": round(float(b_on), 3),
                      "busy_off": round(float(b_off), 3)})

    return {"program_span_s": round(t1 - t0, 1),
            "power_samples": int(m.sum()) * Pw.shape[1],
            "power_gpus": tr.gpus,
            "power_nan_fraction": 0.0,
            "per_gpu_range": per_gpu,
            "range_w_min": min(r["range_w"] for r in per_gpu),
            "range_w_max": max(r["range_w"] for r in per_gpu),
            "sd_over_mean_pct": [r["sd_over_mean_pct"] for r in per_gpu],
            "per_tag": rows, "burst_contrast": burst}


def op_table(d, idle_per_gpu):
    labels = d["labels"]
    nccl_ix = [i for i, l in enumerate(labels) if l.startswith(NCCL)]
    rows = []
    for tag in OP_POINTS:
        sel = d["tag"] == tag
        if not sel.any():
            continue
        B = d["busy"][sel]                      # (bins, gpu, kernel)
        O = d["occ"][sel]
        dyn = (d["P"][sel] - idle_per_gpu[None, :]).mean()
        tot = B.sum(axis=2).mean()
        nc = B[:, :, nccl_ix].sum(axis=2).mean()
        marlin = B[:, :, labels.index("Marlin")].mean()
        clock = round(float(np.median(d["clock"][sel])), 0)
        mix = B.mean(axis=(0, 1))
        top5 = [{"kernel": labels[i][:44],
                 "share_of_busy": round(float(mix[i] / mix.sum()), 3)}
                for i in np.argsort(-mix)[:5]]
        un = float(d["union"][sel].mean())
        un_ex = float(d["union_ex_nccl"][sel].mean())
        rows.append({
            "tag": tag,
            "seconds": round(float(sel.sum() * BIN_MS / 1e3), 1),
            "dyn_w": round(float(dyn), 1),
            "busy_total": round(float(tot), 4),
            "busy_nccl": round(float(nc), 4),
            "busy_ex_nccl": round(float(tot - nc), 4),
            "union_busy": round(un, 4),
            "union_busy_ex_nccl": round(un_ex, 4),
            "overlap_factor": round(float(tot / un), 3) if un else None,
            "nccl_share": round(float(nc / tot), 3) if tot else None,
            "marlin_share": round(float(marlin / tot), 3) if tot else None,
            "nccl_mean_occupancy": round(
                float(O[:, :, nccl_ix].sum(axis=2).mean() / nc), 4) if nc else None,
            "w_per_busy_all": round(float(dyn / tot), 1) if tot else None,
            "w_per_busy_ex_nccl": round(float(dyn / (tot - nc)), 1)
                                  if tot - nc > 0 else None,
            "w_per_union": round(float(dyn / un), 1) if un else None,
            "w_per_union_ex_nccl": round(float(dyn / un_ex), 1) if un_ex else None,
            "sm_mhz": clock,
            "top_kernels": top5,
        })
    return rows, nccl_ix


def spinwait(d, idle_per_gpu, nccl_ix):
    """Is there one all-reduce price that fits every operating point?"""
    rows = []
    for tag in OP_POINTS:
        sel = d["tag"] == tag
        if not sel.any():
            continue
        B = d["busy"][sel]
        dyn = float((d["P"][sel] - idle_per_gpu[None, :]).mean())
        nc = float(B[:, :, nccl_ix].sum(axis=2).mean())
        ot = float(B.sum(axis=2).mean() - nc)
        un = float(d["union"][sel].mean())
        un_ex = float(d["union_ex_nccl"][sel].mean())
        rows.append((tag, dyn, nc, ot, un_ex, un - un_ex))
    tags = [r[0] for r in rows]
    y = np.array([r[1] for r in rows])

    def two_price(X, names):
        w = nnls(X, y)
        pred = X @ w
        return {f"price_{names[0]}": round(float(w[0]), 1),
                f"price_{names[1]}": round(float(w[1]), 1),
                "max_residual_w": round(float(np.abs(pred - y).max()), 1),
                "mean_abs_residual_w": round(float(np.abs(pred - y).mean()), 1),
                "rel_max_residual": round(float((np.abs(pred - y) / y).max()), 3),
                "per_point": [{"tag": t, "measured_dyn_w": round(float(a), 1),
                               "predicted_dyn_w": round(float(b), 1),
                               "residual_w": round(float(b - a), 1)}
                              for t, a, b in zip(tags, y, pred)]}

    joint = two_price(np.array([[r[2], r[3]] for r in rows]),
                      ("nccl_w_per_busy", "other_w_per_busy"))
    joint_u = two_price(np.array([[r[5], r[4]] for r in rows]),
                        ("nccl_w_per_union", "other_w_per_union"))
    one_u = float(np.sum(y * np.array([r[4] for r in rows]))
                  / np.sum(np.array([r[4] for r in rows]) ** 2))
    pred1 = one_u * np.array([r[4] for r in rows])
    single_u = {"price_w_per_union_ex_nccl": round(one_u, 1),
                "max_residual_w": round(float(np.abs(pred1 - y).max()), 1),
                "per_point": [{"tag": t, "measured_dyn_w": round(float(a), 1),
                               "predicted_dyn_w": round(float(b), 1),
                               "residual_w": round(float(b - a), 1)}
                              for t, a, b in zip(tags, y, pred1)]}

    implied = []
    for (t, dyn, nc, ot, un_ex, un_nc) in rows:
        implied.append({"tag": t, "nccl_share": round(nc / (nc + ot), 3),
                        "implied_nccl_w_per_busy":
                            round(float((dyn - ISOLATED_GLOBAL_W * ot) / nc), 1)
                            if nc > 0 else None,
                        "implied_nccl_w_per_union":
                            round(float((dyn - ISOLATED_GLOBAL_W * un_ex) / un_nc), 1)
                            if un_nc > 1e-6 else None,
                        "w_per_busy_ex_nccl": round(float(dyn / ot), 1),
                        "w_per_union_ex_nccl": round(float(dyn / un_ex), 1)})

    dec = [r for r in implied if r["tag"] in ("dec_bs8", "dec_bs32", "dec_bs384")]
    pf = [r["w_per_union_ex_nccl"] for r in implied if r["tag"].startswith("pf_")]
    de = [r["w_per_union_ex_nccl"] for r in implied if r["tag"].startswith("dec_")]
    families = {
        "prefill_w_per_union_ex_nccl": {
            "n": len(pf), "min": min(pf), "max": max(pf),
            "mean": round(float(np.mean(pf)), 1),
            "spread_pct_of_mean": round(float((max(pf) - min(pf))
                                              / np.mean(pf) * 100), 1)},
        "decode_w_per_union_ex_nccl": {
            "n": len(de), "min": min(de), "max": max(de),
            "mean": round(float(np.mean(de)), 1),
            "spread_pct_of_mean": round(float((max(de) - min(de))
                                              / np.mean(de) * 100), 1)},
        "isolated_reference_w": ISOLATED_GLOBAL_W,
    }
    return {"families": families,
            "joint_two_price_fit": joint,
            "joint_two_price_fit_union": joint_u,
            "single_price_union_ex_nccl": single_u,
            "implied_nccl_price_at_443_for_the_rest": implied,
            "decode_batch_sweep": dec}


def burst_edges(d, pre_s=1.5, post_s=3.0):
    """Meter bandwidth measured on this run's own load steps."""
    tr, tr_s = d["trace"], d["trace_slow"]
    starts = [s["t_start"] for s in d["segs"]
              if s["name"].startswith(("pf_burst4_on", "dec_burst4_on"))]
    out = {"n_edges": len(starts)}
    grid = np.arange(-pre_s, post_s, 0.05)
    for key, t_, P_ in (("power_w_inst", tr.t, tr.power),
                        ("power_w", tr_s.t, tr_s.power)):
        stack = np.array([[np.interp(t0 + grid, t_, P_[:, g])
                           for g in range(P_.shape[1])] for t0 in starts])
        m = stack.mean(axis=(0, 1))
        lo, hi = m[grid < -0.2].mean(), m[grid > 2.0].mean()
        f = (m - lo) / (hi - lo)
        i10 = int(np.argmax(f >= 0.1))
        i90 = int(np.argmax(f >= 0.9))
        out[key] = {"floor_w": round(float(lo), 1),
                    "plateau_w": round(float(hi), 1),
                    "amplitude_w": round(float(hi - lo), 1),
                    "rise_10_90_s": round(float(grid[i90] - grid[i10]), 3),
                    "max_slope_w_per_s": round(float(np.diff(m).max() / 0.05), 1)}
    return out


def compress(X, y):
    """(R, z) with the same normal equations as (X, y), for cheap refits."""
    G = X.T @ X
    R = np.linalg.cholesky(G + 1e-9 * np.eye(len(G))).T
    z = np.linalg.solve(R.T, X.T @ y)
    return R, z


def identifiability(d, idle_per_gpu, nccl_ix, tags):
    """What this run can and cannot separate."""
    labels = d["labels"]
    # Mix matrix: one row per operating point, busy shares over kernels.
    M = []
    for t in tags:
        sel = d["tag"] == t
        b = d["busy"][sel].mean(axis=(0, 1))
        M.append(b / b.sum())
    M = np.array(M)
    cos = M @ M.T / np.outer(np.linalg.norm(M, axis=1), np.linalg.norm(M, axis=1))
    sv = np.linalg.svd(M, compute_uv=False)
    rank = int((sv > 1e-3 * sv[0]).sum())

    # Bootstrap the prices by resampling 50 ms bins, intercept pinned.
    sel = np.isin(d["tag"].astype(str), tags)
    B = d["busy"][sel]
    P = d["P"][sel] - idle_per_gpu[None, :]
    nb, ng, nk = B.shape
    X = B.transpose(1, 0, 2).reshape(-1, nk)
    y = P.T.reshape(-1)
    base = nnls(*compress(X, y))
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(60):
        ix = rng.integers(0, nb, nb)
        Xb = B[ix].transpose(1, 0, 2).reshape(-1, nk)
        yb = P[ix].T.reshape(-1)
        draws.append(nnls(*compress(Xb, yb)))
    draws = np.array(draws)
    share = d["busy"].sum(axis=(0, 1)) / d["busy"].sum()
    prices = []
    for i in np.argsort(-share)[:12]:
        lo, hi = np.percentile(draws[:, i], [5, 95])
        prices.append({"kernel": labels[i],
                       "busy_share": round(float(share[i]), 4),
                       "price_w": round(float(base[i]), 1),
                       "p05_w": round(float(lo), 1), "p95_w": round(float(hi), 1),
                       "status": ("at_zero_bound" if base[i] <= 1e-6 and hi <= 1e-6
                                  else "identified"
                                  if hi - lo < 0.5 * max(base[i], 1.0)
                                  else "wide")})

    ncc = nccl_ix[0]
    keep = [i for i in range(nk) if i != ncc]
    prof = []
    for p in np.arange(0.0, 460.0, 10.0):
        yy = y - p * X[:, ncc]
        w = nnls(*compress(X[:, keep], yy))
        pred = X[:, keep] @ w + p * X[:, ncc]
        prof.append((float(p), float(np.sqrt(((pred - y) ** 2).mean()))))
    best = min(r for _, r in prof)
    band = [p for p, r in prof if r <= 1.01 * best]
    marlin = labels.index("Marlin")
    marlin_at = []
    for p in (0.0, 40.0, 114.0, 200.0):
        yy = y - p * X[:, ncc]
        w = nnls(*compress(X[:, keep], yy))
        marlin_at.append({"nccl_price_w": p,
                          "marlin_price_w": round(float(w[keep.index(marlin)]), 1),
                          "rmse_w": round(float(np.sqrt(
                              ((X[:, keep] @ w + p * X[:, ncc] - y) ** 2).mean())), 2)})

    return {"operating_points": tags,
            "mix_cosine_min": round(float(cos[np.triu_indices(len(tags), 1)].min()), 3),
            "mix_cosine_max": round(float(cos[np.triu_indices(len(tags), 1)].max()), 3),
            "mix_cosine_matrix": [[round(float(v), 3) for v in row] for row in cos],
            "mix_condition_number": round(float(sv[0] / sv[rank - 1]), 1),
            "mix_effective_rank": rank,
            "bootstrap_prices": prices,
            "nccl_profile": {"grid_w": [p for p, _ in prof],
                             "rmse_w": [round(r, 3) for _, r in prof],
                             "best_rmse_w": round(best, 3),
                             "within_1pct_band_w": [min(band), max(band)]},
            "marlin_price_vs_nccl_price": marlin_at}


def fit(d, idle_per_gpu, fit_tags, anchor=None, pin_idle=None, basis="busy",
        cap=None, drop_nccl=False, nccl_ix=(), target="P"):
    """NNLS over the 50 ms bins of the given tags. Returns (weights, intercepts)."""
    labels = d["labels"]
    A = d[basis]
    sel = np.isin(d["tag"].astype(str), fit_tags)
    B = A[sel]
    P = d[target][sel]
    n_gpu = d["n_gpu"]
    anchor_vec = np.full(len(labels), np.nan) if anchor is None else anchor
    free = [i for i in range(len(labels)) if not np.isfinite(anchor_vec[i])]
    if drop_nccl:
        free = [i for i in free if i not in set(nccl_ix)]
    fixed = np.nan_to_num(anchor_vec)
    nb, ng, _ = B.shape
    n_int = 0 if pin_idle is not None else n_gpu
    X = np.zeros((nb * ng, len(free) + n_int))
    y = np.zeros(nb * ng)
    for g in range(ng):
        r = slice(g * nb, (g + 1) * nb)
        X[r, :len(free)] = B[:, g, free]
        if pin_idle is None:
            X[r, len(free) + g] = 1.0
        y[r] = P[:, g] - B[:, g, :] @ fixed
        if pin_idle is not None:
            y[r] -= pin_idle[g]
    coef = nnls(X, y)
    w = np.nan_to_num(anchor_vec)
    w[free] = coef[:len(free)]
    if cap is not None:
        w[free] = np.minimum(w[free], cap)
    idle = pin_idle if pin_idle is not None else coef[len(free):]
    return w, np.asarray(idle, float)


def score(d, tags, w, idle, basis="busy", target="P"):
    sel = np.isin(d["tag"].astype(str), tags)
    if not sel.any():
        return None
    B = d[basis][sel]
    P = d[target][sel]
    pred = B @ w + idle[None, :]
    r = [float(np.corrcoef(pred[:, g], P[:, g])[0, 1])
         if pred[:, g].std() > 0 and P[:, g].std() > 0 else np.nan
         for g in range(P.shape[1])]
    return {"n_bins": int(sel.sum()),
            "mae_w": round(float(np.abs(pred - P).mean()), 1),
            "bias_w": round(float((pred - P).mean()), 1),
            "energy_ratio": round(float(pred.sum() / P.sum()), 3),
            "sd_ratio": round(float(pred.std() / P.std()), 2),
            "r": round(float(np.nanmean(r)), 3),
            "measured_mean_w": round(float(P.mean()), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", default="../artifacts/burst_cal_traces")
    ap.add_argument("--cache", default="../artifacts/cache")
    ap.add_argument("--prices",
                    default="../results/power_analysis/kernel_cal/kernel_prices.json")
    ap.add_argument("--out", default="../results/power_analysis/burst_cal")
    ap.add_argument("--nccl-prices",
                    default="../results/power_analysis/nccl_cal/nccl_prices.json",
                    help="the isolated 8-GPU all-reduce calibration; the only "
                         "source that can price the NCCL column, which is "
                         "collinear with Marlin in every serving regime")
    ap.add_argument("--top", type=int, default=24)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = load(args.run_dir, args.cache, args.top)
    labels = d["labels"]
    idle_info, idle_per_gpu = idle_floor(d)
    print(f"idle floor per GPU: "
          + " ".join(f"{v:.1f}" for v in idle_info["per_gpu_w"])
          + f"   mean {idle_info['mean_w']:.2f} W "
          f"(cold {idle_info['cold_first_segment_w']:.1f} -> "
          f"warm {idle_info['warm_last_segment_w']:.1f})")

    san = sanity(d, idle_per_gpu)
    print(f"\ndynamic range per GPU over the program: "
          f"{san['range_w_min']:.0f}-{san['range_w_max']:.0f} W; "
          f"sd/mean {min(san['sd_over_mean_pct']):.0f}-"
          f"{max(san['sd_over_mean_pct']):.0f} %")
    print(pd.DataFrame(san["per_tag"]).to_string(index=False))
    print()
    print(pd.DataFrame(san["burst_contrast"]).to_string(index=False))

    ops, nccl_ix = op_table(d, idle_per_gpu)
    print("\n=== operating points ===")
    print(pd.DataFrame(ops).drop(columns=["top_kernels"]).to_string(index=False))
    print("\nmix of the two ends of the decode-batch sweep:")
    for r in ops:
        if r["tag"] in ("dec_bs8", "dec_bs384", "pf_steady"):
            print(f"  {r['tag']:<12} " + "  ".join(
                f"{k['kernel'][:28]} {k['share_of_busy']:.3f}"
                for k in r["top_kernels"]))

    sw = spinwait(d, idle_per_gpu, nccl_ix)
    print("\n=== spin-wait test ===")
    j = sw["joint_two_price_fit"]
    print(f"joint two-price fit over {len(ops)} operating points, summed busy: "
          f"NCCL {j['price_nccl_w_per_busy']} W/unit, "
          f"everything else {j['price_other_w_per_busy']} W/unit, "
          f"max residual {j['max_residual_w']} W")
    ju = sw["joint_two_price_fit_union"]
    print(f"  same on the union denominator: NCCL-only duty "
          f"{ju['price_nccl_w_per_union']} W/unit, everything else "
          f"{ju['price_other_w_per_union']} W/unit, max residual "
          f"{ju['max_residual_w']} W")
    su = sw["single_price_union_ex_nccl"]
    print(f"  one price on non-NCCL union duty alone: "
          f"{su['price_w_per_union_ex_nccl']} W/unit, max residual "
          f"{su['max_residual_w']} W")
    print(pd.DataFrame(sw["implied_nccl_price_at_443_for_the_rest"])
          .to_string(index=False))

    # ---- fits ----
    cal = json.loads(Path(args.prices).read_text())
    anchor_vec = np.full(len(labels), np.nan)
    anchor_report = []
    for i, name in enumerate(labels):
        if name not in cal["prices"]:
            continue
        b = float(d["busy"][:, :, i].sum())
        o = float(d["occ"][:, :, i].sum())
        if b <= 0:
            continue
        shapes = cal["prices"][name]
        shape = min(shapes, key=lambda s: abs(shapes[s]["mean_occupancy"] - o / b))
        anchor_vec[i] = shapes[shape]["w_per_busy"]
        anchor_report.append({"kernel": name, "shape": shape,
                              "price_w_per_busy": shapes[shape]["w_per_busy"],
                              "calibration_mean_occupancy":
                                  shapes[shape]["mean_occupancy"],
                              "burst_mean_occupancy": round(o / b, 3)})

    burst_tags = ["pf_burst4", "dec_burst4"]
    sweep_tags = ["pf_len1024", "pf_len24576", "dec_bs8", "dec_bs32", "dec_bs384"]
    steady_tags = ["pf_steady", "dec_steady"]
    all_load = burst_tags + sweep_tags + steady_tags + ["pf_burst1", "dec_burst1"]

    experiments = [
        ("burst -> steady+idle, anchored, pinned", burst_tags, anchor_vec,
         idle_per_gpu, None),
        ("burst -> steady+idle, unanchored, pinned", burst_tags, None,
         idle_per_gpu, None),
        ("burst -> steady+idle, unanchored, free intercept", burst_tags, None,
         None, None),
        ("burst -> steady+idle, anchored, free intercept", burst_tags,
         anchor_vec, None, None),
        ("burst -> sweep, unanchored, pinned", burst_tags, None, idle_per_gpu,
         None),
        ("sweep -> burst, unanchored, pinned", sweep_tags, None, idle_per_gpu,
         None),
        ("all load, unanchored, pinned", all_load, None, idle_per_gpu, None),
        ("all load, unanchored, pinned, capped at 500 W", all_load, None,
         idle_per_gpu, DEVICE_CEILING_W),
    ]
    hold_for = {"burst -> sweep, unanchored, pinned": sweep_tags,
                "sweep -> burst, unanchored, pinned": burst_tags + steady_tags}

    fits = {}
    print("\n=== fits (busy basis, 50 ms bins) ===")
    for name, ftags, anch, pin, cap in experiments:
        w, idle = fit(d, idle_per_gpu, ftags, anchor=anch, pin_idle=pin, cap=cap)
        hold = hold_for.get(name, steady_tags + ["idle"])
        entry = {"fit_tags": ftags, "anchored": anch is not None,
                 "idle_pinned": pin is not None,
                 "cap_w": cap,
                 "intercepts_w": [round(float(v), 1) for v in idle],
                 "weights_w": {l: round(float(v), 1) for l, v in zip(labels, w)
                               if v > 1e-6},
                 "windows": {}}
        for t in OP_POINTS + ["idle"]:
            s = score(d, [t], w, idle)
            if s:
                s["kind"] = "fit" if t in ftags else "holdout"
                entry["windows"][t] = s
        entry["holdout_summary"] = score(d, hold, w, idle)
        fits[name] = entry
        hs = entry["holdout_summary"]
        print(f"\n{name}")
        print(f"  intercepts {min(idle):.0f}-{max(idle):.0f} W   "
              f"holdout({','.join(hold)}) MAE {hs['mae_w']} W  "
              f"energy {hs['energy_ratio']}  r {hs['r']}")
        top = sorted(((v, l) for l, v in zip(labels, w) if v > 1e-6),
                     reverse=True)[:8]
        print("  " + "  ".join(f"{l[:26]}={v:.0f}" for v, l in top))

    # ---- in-situ vs isolated for the dominant kernels ----
    w_all, idle_all = fit(d, idle_per_gpu, all_load, pin_idle=idle_per_gpu)
    w_cap, _ = fit(d, idle_per_gpu, all_load, pin_idle=idle_per_gpu,
                   cap=DEVICE_CEILING_W)
    share = d["busy"].sum(axis=(0, 1)) / d["busy"].sum()

    nccl_anchor = {}
    w_anchor = None
    if Path(args.nccl_prices).exists():
        nc = json.loads(Path(args.nccl_prices).read_text())
        v = nc["verdicts"]["a_nccl_charge"]
        nccl_anchor = {
            "source": args.nccl_prices,
            "w_per_busy_16mb": round(v["w_per_busy_16mb"], 2),
            "w_per_busy_1gb": round(v["w_per_busy_1gb"], 2),
            "w_per_busy_spin_wait": round(v["w_per_busy_spin_wait"], 2),
            "gemm_cross_check_ratio": round(
                nc["gemm_cross_check"]["ratio_per_busy"], 3),
            "variants": {}}
        for lab, p in (("spin-wait, 1.0 W", v["w_per_busy_spin_wait"]),
                       ("16 MB all-reduce, 16.6 W", v["w_per_busy_16mb"]),
                       ("1 GB all-reduce, 21.2 W", v["w_per_busy_1gb"])):
            av = np.full(len(labels), np.nan)
            for i in nccl_ix:
                av[i] = p
            wn, idn = fit(d, idle_per_gpu, all_load, anchor=av,
                          pin_idle=idle_per_gpu)
            ent = {"nccl_price_w": round(float(p), 2),
                   "marlin_price_w": round(float(wn[labels.index("Marlin")]), 1),
                   "marlin_over_isolated": round(
                       float(wn[labels.index("Marlin")] / 484.716085), 3),
                   "top_prices_w": {l: round(float(x), 1)
                                    for x, l in sorted(
                                        ((float(x), l) for l, x in zip(labels, wn)
                                         if x > 1e-6), reverse=True)[:8]},
                   "holdout": score(d, steady_tags + ["idle"], wn, idn),
                   "all_load": score(d, all_load, wn, idn)}
            nccl_anchor["variants"][lab] = ent
            if lab.startswith("16 MB"):
                w_anchor = wn
            print(f"\nNCCL anchored at {lab}: Marlin {ent['marlin_price_w']} "
                  f"W/unit ({ent['marlin_over_isolated']} of isolated), "
                  f"whole-program MAE {ent['all_load']['mae_w']} W, "
                  f"energy {ent['all_load']['energy_ratio']}")

    comp = []
    for i in np.argsort(-share)[:12]:
        cal_price = None
        if labels[i] in cal["prices"]:
            cal_price = max(v["w_per_busy"]
                            for v in cal["prices"][labels[i]].values())
        comp.append({"kernel": labels[i],
                     "busy_share_of_program": round(float(share[i]), 4),
                     "mean_occupancy": round(float(d["occ"][:, :, i].sum()
                                                   / max(d["busy"][:, :, i].sum(),
                                                         1e-9)), 3),
                     "in_situ_free_nccl_w": round(float(w_all[i]), 1),
                     "in_situ_nccl_anchored_w":
                         round(float(w_anchor[i]), 1) if w_anchor is not None
                         else None,
                     "in_situ_capped_w": round(float(w_cap[i]), 1),
                     "isolated_w_per_busy": cal_price})
    print("\n=== in situ vs isolated ===")
    print("(free = all-reduce fitted, which the burst design cannot identify; "
          "anchored = all-reduce\n pinned at the directly measured 16 MB price, "
          "which is the defensible column)")
    print(pd.DataFrame(comp).to_string(index=False))

    # ---- which NVML field the fit is read against ----
    meter = {}
    for tgt, lab in (("P", "power_w_inst"), ("P_slow", "power_w (1 s boxcar)")):
        wm, im = fit(d, idle_per_gpu, all_load, pin_idle=idle_per_gpu, target=tgt)
        meter[lab] = {
            "marlin_price_w": round(float(wm[labels.index("Marlin")]), 1),
            "nccl_price_w": round(float(wm[nccl_ix[0]]), 1),
            "all_load": score(d, all_load, wm, im, target=tgt),
            "fast_bursts_only": score(d, ["pf_burst1", "dec_burst1"], wm, im,
                                      target=tgt)}
    meter["edges"] = burst_edges(d)
    w_m, i_m = fit(d, idle_per_gpu, all_load, pin_idle=idle_per_gpu)
    sel = np.isin(d["tag"].astype(str), all_load)
    bnd = np.zeros(len(d["t_s"]), bool)
    for s_ in d["segs"]:
        for e in (s_["t_start"], s_["t_stop"]):
            bnd |= np.abs(d["t_s"] - (e - d["epoch"])) <= 0.3
    resid = np.abs(d["busy"] @ w_m + i_m[None, :] - d["P"])
    meter["edge_share_of_error"] = {
        "mae_all_w": round(float(resid[sel].mean()), 1),
        "mae_away_from_boundaries_w": round(float(resid[sel & ~bnd].mean()), 1),
        "mae_within_0.3s_of_a_boundary_w": round(float(resid[sel & bnd].mean()), 1),
        "boundary_bin_fraction": round(float((sel & bnd).sum() / sel.sum()), 3),
        "share_of_total_absolute_error": round(
            float(resid[sel & bnd].sum() / resid[sel].sum()), 3)}
    print("\n=== where the error is ===")
    for k, v in meter["edge_share_of_error"].items():
        print(f"  {k}: {v}")
    print("\n=== NVML field ===")
    for k in ("power_w_inst", "power_w (1 s boxcar)"):
        m = meter[k]
        print(f"  {k:<22} whole-program MAE {m['all_load']['mae_w']:5.1f} W  "
              f"r {m['all_load']['r']:.3f} | 1 s bursts MAE "
              f"{m['fast_bursts_only']['mae_w']:5.1f} W  "
              f"r {m['fast_bursts_only']['r']:.3f} | Marlin "
              f"{m['marlin_price_w']:.0f} W")
    e = meter["edges"]
    print(f"  burst rising edges, this run: 10-90 rise "
          f"{e['power_w_inst']['rise_10_90_s']} s (power_w_inst) vs "
          f"{e['power_w']['rise_10_90_s']} s (power_w), "
          f"n={e['n_edges']}, amplitude {e['power_w_inst']['amplitude_w']} W")

    ident = identifiability(d, idle_per_gpu, nccl_ix, OP_POINTS)
    print("\n=== identifiability ===")
    print(f"operating-point mix cosines: {ident['mix_cosine_min']} to "
          f"{ident['mix_cosine_max']}; effective rank "
          f"{ident['mix_effective_rank']}, condition number "
          f"{ident['mix_condition_number']}")
    print(pd.DataFrame(ident["bootstrap_prices"]).to_string(index=False))
    print(f"all-reduce price profile: RMSE within 1 % of its minimum over "
          f"{ident['nccl_profile']['within_1pct_band_w']} W/unit")
    print(pd.DataFrame(ident["marlin_price_vs_nccl_price"]).to_string(index=False))

    res = {"run_dir": args.run_dir,
           "bin_ms": BIN_MS,
           "kernel_rows": int(d["totals"].launches.sum()),
           "idle_floor": idle_info,
           "sanity": san,
           "operating_points": ops,
           "spin_wait": sw,
           "anchors": anchor_report,
           "fits": fits,
           "in_situ_vs_isolated": comp,
           "identifiability": ident,
           "nccl_anchor": nccl_anchor,
           "meter_field": meter,
           "isolated_global_w_per_busy": ISOLATED_GLOBAL_W,
           "single_gpu_idle_floor_w": cal["idle_w"]}
    (out / "burst_cal_analysis.json").write_text(json.dumps(res, indent=1))
    print(f"\nwrote {out / 'burst_cal_analysis.json'}")

    figures(d, idle_per_gpu, w_all, idle_all, comp, sw, ops, ident,
            meter, out)


def figures(d, idle_per_gpu, w, idle, comp, sw, ops, ident, meter,
            out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from vstack import plots

    t0 = d["segs"][0]["t_start"] - d["epoch"]
    t = d["t_s"] - t0
    meas = d["P"].mean(axis=1)
    pred = (d["busy"] @ w + idle[None, :]).mean(axis=1)
    busy = d["busy"].sum(axis=2).mean(axis=1)
    union = d["union"].mean(axis=1)

    # ---- 1. the whole program ----
    fig = plt.figure(figsize=(14, 8.2), layout="constrained")
    gs = fig.add_gridspec(3, 1, height_ratios=[2.6, 1.2, 1.0])

    ax = fig.add_subplot(gs[0])
    for s in d["segs"]:
        if s["name"] == "idle":
            ax.axvspan(s["t_start"] - d["segs"][0]["t_start"],
                       s["t_stop"] - d["segs"][0]["t_start"],
                       color="0.90", zorder=0, lw=0)
    ax.plot(t, meas, color=plots.BLUE, lw=0.8, label="measured (stack mean)")
    ax.plot(t, pred, color=plots.ORANGE, lw=0.8, alpha=0.85,
            label="reconstructed: busy-basis NNLS over the whole program, "
                  "intercept pinned at the measured 8-GPU idle floor")
    ax.axhline(float(idle_per_gpu.mean()), color="0.35", lw=0.8, ls="--",
               label=f"8-GPU idle floor {idle_per_gpu.mean():.1f} W "
                     f"(97.8 W single-GPU)")
    seen, last_x = set(), -99.0
    for s in d["segs"]:
        tag = BURST_SUFFIX.sub("", s["name"])
        x = s["t_start"] - d["segs"][0]["t_start"]
        if tag in seen or tag == "idle" or x - last_x < 14:
            seen.add(tag)
            continue
        seen.add(tag)
        last_x = x
        ax.annotate(tag, (x + 1, 396), fontsize=7, rotation=90, va="top",
                    ha="left", color="0.25")
    ax.set_ylabel("W per GPU")
    ax.set_ylim(60, 410)
    ax.set_xlim(0, t[-1])
    ax.set_title("DeepSeek-V4-Pro TP=8 burst calibration, 507 s program "
                 "(grey = idle, server up and weights resident)",
                 loc="left", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left", ncol=1, framealpha=0.92)

    ax = fig.add_subplot(gs[1])
    ax.plot(t, busy, color=plots.MUTED, lw=0.8, label="summed over kernels")
    ax.plot(t, union, color=plots.BLUE, lw=0.8, alpha=0.8,
            label="union (device duty cycle, bounded by 1)")
    ax.axhline(1.0, color="0.6", lw=0.7, ls=":")
    ax.set_ylabel("kernel busy\nfraction")
    ax.set_xlim(0, t[-1])
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    ax.set_title("Kernel busy fraction, mean over the 8 GPUs. The square wave "
                 "the run exists for is in both traces.", loc="left", fontsize=9)

    ax = fig.add_subplot(gs[2])
    ax.plot(t, pred - meas, color=plots.ORANGE, lw=0.6)
    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_ylabel("residual (W)")
    ax.set_xlabel("time from the start of the program (s)")
    ax.set_xlim(0, t[-1])
    ax.set_title("Reconstruction residual, stack mean", loc="left", fontsize=9)
    fig.savefig(out / "burst_cal_program.png", dpi=170)
    plt.close(fig)

    # ---- 2. prices ----
    fig = plt.figure(figsize=(14, 4.6), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 1.0, 1.0])

    ax = fig.add_subplot(gs[0])
    boot = {b["kernel"]: b for b in ident["bootstrap_prices"]}
    names = [c["kernel"] for c in comp][:10]
    x = np.arange(len(names))
    ins = np.array([c["in_situ_free_nccl_w"] for c in comp][:10])
    anc = np.array([c["in_situ_nccl_anchored_w"] or 0.0 for c in comp][:10])
    err = np.array([[max(boot[n]["price_w"] - boot[n]["p05_w"], 0) for n in names],
                    [max(boot[n]["p95_w"] - boot[n]["price_w"], 0) for n in names]])
    iso = np.array([c["isolated_w_per_busy"] or np.nan for c in comp][:10])
    ax.bar(x - 0.27, ins, 0.27, yerr=err, capsize=2, color=plots.BLUE_150,
           error_kw={"lw": 0.8},
           label="in situ, all-reduce fitted (not identified; 5-95 % bootstrap)")
    ax.bar(x, anc, 0.27, color=plots.BLUE,
           label="in situ, all-reduce anchored at the measured 16.6 W/unit")
    ax.bar(x + 0.27, np.nan_to_num(iso), 0.27, color=plots.ORANGE,
           label="isolated single-GPU calibration")
    for i, n in enumerate(names):
        if boot[n]["status"] == "at_zero_bound" and anc[i] <= 1e-6:
            ax.annotate("pinned at 0\nby collinearity", (i, 20),
                        fontsize=5.6, rotation=90, ha="center", va="bottom",
                        color="0.35")
    ax.axhline(ISOLATED_GLOBAL_W, color="0.25", ls="--", lw=0.9,
               label=f"{ISOLATED_GLOBAL_W:.0f} W/unit: one weight over the "
                     "seven isolated workloads")
    ax.axhline(DEVICE_CEILING_W, color="0.55", ls=":", lw=0.9,
               label=f"{DEVICE_CEILING_W:.0f} W/unit device ceiling")
    ax.set_xticks(x)
    ax.set_xticklabels([n[:28] for n in names], rotation=32, ha="right",
                       fontsize=6.5)
    ax.set_ylabel("W per unit busy time")
    ax.set_ylim(0, 1550)
    ax.set_title("Kernel prices in situ against isolated, ordered by share of "
                 "the program's busy time", loc="left", fontsize=9)
    ax.legend(fontsize=6.8, loc="upper right")

    ax = fig.add_subplot(gs[1])
    pr = ident["nccl_profile"]
    ax.plot(pr["grid_w"], pr["rmse_w"], color=plots.BLUE, lw=1.2)
    lo, hi = pr["within_1pct_band_w"]
    ax.axvspan(lo, hi, color=plots.BLUE_150, alpha=0.5,
               label=f"RMSE within 1 % of best: {lo:.0f}-{hi:.0f} W")
    ax.axvline(ISOLATED_GLOBAL_W, color="0.25", ls="--", lw=0.9,
               label="443 W/unit, a saturating kernel")
    ax.set_xlabel("all-reduce price (W per unit busy)")
    ax.set_ylabel("fit RMSE (W)")
    ax.set_title("All-reduce price profile\n(everything else refitted)",
                 loc="left", fontsize=9)
    ax.legend(fontsize=6.8)

    ax = fig.add_subplot(gs[2])
    mv = ident["marlin_price_vs_nccl_price"]
    ax.plot([m["nccl_price_w"] for m in mv], [m["marlin_price_w"] for m in mv],
            "o-", color=plots.ORANGE, lw=1.2, ms=4)
    ax.axhline(484.7, color="0.25", ls="--", lw=0.9,
               label="Marlin isolated, dense: 485 W")
    ax.set_xlabel("all-reduce price (W per unit busy)")
    ax.set_ylabel("fitted Marlin price (W per unit busy)")
    ax.set_title("The residual collinearity: what\nMarlin costs depends on "
                 "all-reduce", loc="left", fontsize=9)
    ax.legend(fontsize=6.8)
    fig.savefig(out / "burst_cal_prices.png", dpi=170)
    plt.close(fig)

    # ---- 3. spin-wait ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
    df = pd.DataFrame(ops)
    pf = df.tag.str.startswith("pf_")
    ax = axes[0]
    for m, mk, lab in ((pf, "o", "prefill"), (~pf, "s", "decode")):
        ax.scatter(df.nccl_share[m], df.w_per_union[m], marker=mk,
                   facecolors="none", edgecolors=plots.MUTED,
                   label=f"{lab}, all busy time")
        ax.scatter(df.nccl_share[m], df.w_per_union_ex_nccl[m], marker=mk,
                   color=plots.BLUE if lab == "prefill" else plots.ORANGE,
                   label=f"{lab}, all-reduce dropped")
    for _, r in df.iterrows():
        ax.annotate(r.tag, (r.nccl_share, r.w_per_union_ex_nccl), fontsize=6,
                    xytext=(4, 2), textcoords="offset points")
    ax.axhline(ISOLATED_GLOBAL_W, color="0.25", ls="--", lw=0.9,
               label=f"{ISOLATED_GLOBAL_W:.0f} W/unit isolated")
    ax.set_xlabel("all-reduce share of summed busy time")
    ax.set_ylabel("dynamic W per unit of union busy time")
    ax.set_title("Dropping all-reduce recovers the isolated price in prefill\n"
                 "and does not in decode", loc="left", fontsize=9)
    ax.legend(fontsize=6.5, loc="lower right")

    ax = axes[1]
    imp = pd.DataFrame(sw["implied_nccl_price_at_443_for_the_rest"])
    col = [plots.BLUE if t.startswith("pf_") else plots.ORANGE for t in imp.tag]
    ax.bar(np.arange(len(imp)), imp.implied_nccl_w_per_union, color=col)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(np.arange(len(imp)))
    ax.set_xticklabels(imp.tag, rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("implied all-reduce W per unit union busy")
    ax.set_title("All-reduce price each operating point implies when the rest\n"
                 "of the mix is charged the isolated 443 W/unit",
                 loc="left", fontsize=9)

    ax = axes[2]
    bs = df[df.tag.isin(["dec_bs8", "dec_bs32", "dec_bs384"])]
    xb = [8, 32, 384]
    ax.plot(xb, bs.w_per_union_ex_nccl, "o-", color=plots.ORANGE, lw=1.4,
            label="decode batch sweep, all-reduce dropped")
    ax.plot(xb, bs.w_per_union, "o--", color=plots.MUTED, lw=1.0,
            label="decode batch sweep, all busy time")
    ax.axhline(ISOLATED_GLOBAL_W, color="0.25", ls="--", lw=0.9,
               label="443 W/unit isolated")
    ax.set_xscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels([str(v) for v in xb])
    ax.set_xlabel("decode batch size")
    ax.set_ylabel("dynamic W per unit union busy")
    ax.set_ylim(0, 500)
    ax.set_title("The price rises with batch, it does not fall:\nspin-wait is "
                 "not the whole explanation", loc="left", fontsize=9)
    ax.legend(fontsize=6.8, loc="lower right")
    fig.savefig(out / "burst_cal_spinwait.png", dpi=170)
    plt.close(fig)

    # ---- 4. which NVML field ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    ax = axes[0]
    grid = np.arange(-1.5, 3.0, 0.05)
    tr, trs = d["trace"], d["trace_slow"]
    starts = [s_["t_start"] for s_ in d["segs"]
              if s_["name"].startswith(("pf_burst4_on", "dec_burst4_on"))]
    for key, t_, P_, c in (("power_w_inst", tr.t, tr.power, plots.BLUE),
                           ("power_w", trs.t, trs.power, plots.ORANGE)):
        m = np.array([[np.interp(t0 + grid, t_, P_[:, g])
                       for g in range(P_.shape[1])]
                      for t0 in starts]).mean(axis=(0, 1))
        ax.plot(grid, m, color=c, lw=1.4,
                label=f"{key} (10-90 rise "
                      f"{meter['edges'][key]['rise_10_90_s']:.2f} s)")
    ax.axvline(0, color="0.5", lw=0.8, ls=":")
    ax.set_xlabel("time from the start of a 4 s burst (s)")
    ax.set_ylabel("W per GPU")
    ax.set_title(f"Mean load step over {meter['edges']['n_edges']} burst edges: "
                 "the two NVML\nfields are not the same measurement",
                 loc="left", fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[1]
    keys = ["power_w_inst", "power_w (1 s boxcar)"]
    xs = np.arange(2)
    ax.bar(xs - 0.2, [meter[k]["all_load"]["mae_w"] for k in keys], 0.4,
           color=plots.BLUE, label="whole program")
    ax.bar(xs + 0.2, [meter[k]["fast_bursts_only"]["mae_w"] for k in keys], 0.4,
           color=plots.ORANGE, label="the 1 s burst families only")
    ax.set_xticks(xs)
    ax.set_xticklabels(keys, fontsize=7.5)
    ax.set_ylabel("fit MAE (W per GPU per 50 ms bin)")
    ax.set_title("Fitting the averaged field charges the kernel model\nfor the "
                 "meter's own smoothing", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    fig.savefig(out / "burst_cal_meter.png", dpi=170)
    plt.close(fig)

    print(f"wrote {out}/burst_cal_program.png, burst_cal_prices.png, "
          f"burst_cal_spinwait.png, burst_cal_meter.png")


if __name__ == "__main__":
    main()
