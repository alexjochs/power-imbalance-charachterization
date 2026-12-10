#!/usr/bin/env python3
"""Heavy-load capture analysis: utilization, imbalance scaling, PDN consequence.

Usage: analyze_heavy.py [--out ../results/power_analysis/dsv4pro_heavy]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from vstack.traces import PowerTrace
from vstack import pdn

GPU_RATED_W = 600.0  # H200 NVL board rating


def bench_spans(run_dir: Path) -> dict[str, tuple[float, float]]:
    """Reconstruct each benchmark's request phase from its result JSON."""
    out = {}
    for f in sorted(run_dir.glob("bench_*.json")):
        tag = f.stem[len("bench_"):]
        d = json.loads(f.read_text())
        if "date" not in d or "duration" not in d:
            continue
        naive = datetime.strptime(d["date"], "%Y%m%d-%H%M%S")
        utc = naive.replace(tzinfo=timezone.utc).timestamp()
        out[tag] = (utc, float(d["duration"]))
    return out


def resolve_bench_spans(run_dir: Path, trace: PowerTrace) -> dict:
    """Pick the UTC offset that lands the benchmark spans inside the trace."""
    raw = bench_spans(run_dir)
    if not raw:
        return {}
    t0, t1 = trace.t[0], trace.t[-1]
    best, best_off = None, None
    for off_h in range(-12, 15):
        off = off_h * 3600.0
        ends = [utc + off for utc, _ in raw.values()]
        starts = [e - dur for e, (_, dur) in zip(ends, raw.values())]
        if all(t0 <= s and e <= t1 + 60 for s, e in zip(starts, ends)):
            # prefer the offset whose spans sit most snugly inside the trace
            slack = min(min(starts) - t0, t1 - max(ends))
            if best is None or slack < best:
                best, best_off = slack, off
    if best_off is None:
        return {}
    return {tag: (utc + best_off - dur, utc + best_off)
            for tag, (utc, dur) in raw.items()}


def _dist(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {}
    q = np.percentile(x, [50, 95, 99])
    return {"mean": float(x.mean()), "p50": float(q[0]), "p95": float(q[1]),
            "p99": float(q[2]), "max": float(x.max())}


def _safe_r(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def span_metrics(trace: PowerTrace, df: pd.DataFrame, t0: float, t1: float,
                 name: str) -> dict | None:
    """Power level + imbalance decomposition for one time span."""
    w = trace.between(t0, t1)
    if len(w.t) < 10:
        return None
    P = w.power
    pg = P.mean(axis=0)
    dev = w.deviation()
    static = dev.mean(axis=0)
    dyn = dev - static[None, :]
    spread = w.spread()
    stack_mean = float(w.stack_mean().mean())

    d = df[(df.t_wall >= t0) & (df.t_wall <= t1)]
    g = d.groupby("gpu")
    sm = g["sm_mhz"].mean()
    tp = g["temp_c"].mean()
    pw = g["power_w_inst"].mean()

    return {
        "name": name,
        "t0": float(t0), "t1": float(t1),
        "n_samples": int(len(w.t)),
        "duration_s": float(w.t[-1] - w.t[0]),
        # --- utilization ---
        "per_gpu_mean_w": {g_: round(float(v), 1) for g_, v in zip(w.gpus, pg)},
        "stack_mean_w": round(stack_mean, 1),
        "stack_total_w": round(float(P.sum(axis=1).mean()), 1),
        "util_of_rated_pct": round(100.0 * stack_mean / GPU_RATED_W, 1),
        "per_gpu_mean_range_w": [round(float(pg.min()), 1), round(float(pg.max()), 1)],
        "peak_gpu_inst_w": round(float(P.max()), 1),
        "peak_util_pct": round(100.0 * float(P.max()) / GPU_RATED_W, 1),
        "p99_gpu_inst_w": round(float(np.percentile(P, 99)), 1),
        # --- imbalance ---
        "mad_w": round(float(np.abs(dev).mean()), 2),
        "mad_pct_of_mean": round(100.0 * float(np.abs(dev).mean()) / stack_mean, 2),
        "spread_w": {k: round(v, 1) for k, v in _dist(spread).items()},
        "spread_pct_of_mean": round(100.0 * float(spread.mean()) / stack_mean, 2),
        "worst_abs_dev_w": round(float(np.abs(dev).max()), 1),
        "static_offset_w": {g_: round(float(v), 2) for g_, v in zip(w.gpus, static)},
        "dynamic_sd_w": {g_: round(float(v), 2) for g_, v in zip(w.gpus, dyn.std(axis=0))},
        "static_share": round(float(np.abs(static).sum()
                                    / max(np.abs(dev).mean(axis=0).sum(), 1e-9)), 3),
        "coldest_gpu": w.gpus[int(np.argmin(static))],
        "hottest_gpu": w.gpus[int(np.argmax(static))],
        # --- H4 clocks/temps ---
        "sm_mhz_mean": {str(k): round(float(v), 1) for k, v in sm.items()},
        "sm_mhz_spread": round(float(sm.max() - sm.min()), 1),
        "temp_c_mean": {str(k): round(float(v), 1) for k, v in tp.items()},
        "temp_c_spread": round(float(tp.max() - tp.min()), 1),
        "r_temp_vs_power": _safe_r(tp.values, pw.values),
        "r_clock_vs_power": _safe_r(sm.values, pw.values),
    }


def pdn_table(trace: PowerTrace, t0: float, t1: float) -> dict:
    """Stack vs every conventional baseline, interpolated and physical."""
    w = trace.between(t0, t1)
    out = {}
    for mode, phys in (("interpolated", False), ("physical", True)):
        sp = pdn.StackParams(use_physical=phys)
        tab = pdn.compare_all(w, sp)
        out[mode] = {
            name: {
                "conv_loss_w": round(v["conventional"]["avg_loss_w"], 1),
                "conv_loss_frac": round(v["conventional"]["loss_fraction"], 4),
                "stack_loss_w": round(v["stacked"]["avg_loss_w"], 1),
                "stack_loss_frac": round(v["stacked"]["loss_fraction"], 4),
                "loss_reduction": round(v["loss_reduction"], 4),
                "stack_breakdown_w": {k: round(x, 1)
                                      for k, x in v["stacked"]["breakdown_avg_w"].items()},
                "conv_breakdown_w": {k: round(x, 1)
                                     for k, x in v["conventional"]["breakdown_avg_w"].items()},
            } for name, v in tab.items()
        }
        s = pdn.stacked_losses(w, sp)
        out[mode]["_stack_common"] = {
            "balancer_util_p99": round(s["balancer_util_p99"], 4),
            "balancer_overload_frac": round(s["balancer_overload_frac"], 5),
            "imbalance_fraction": round(s["imbalance_fraction"], 5),
            "eta_front_end_eff": round(s["eta_front_end_eff"], 4),
            "balancer_shunt_p99_w": round(float(np.percentile(s["balancer_shunt_w"], 99)), 1),
            "balancer_shunt_max_w": round(float(s["balancer_shunt_w"].max()), 1),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy", default="../artifacts/dsv4pro_heavy")
    ap.add_argument("--light", default="../artifacts/dsv4pro_tp8")
    ap.add_argument("--out", default="../results/power_analysis/dsv4pro_heavy")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"generated": datetime.now().isoformat(timespec="seconds"),
           "gpu_rated_w": GPU_RATED_W}

    runs = {}
    for key, rd in (("heavy", args.heavy), ("light", args.light)):
        rd = Path(rd)
        tr = PowerTrace.load(rd)
        df = pd.read_csv(rd / "power.csv")
        spans = resolve_bench_spans(rd, tr)
        runs[key] = (rd, tr, df, spans)
        res.setdefault("runs", {})[key] = {
            "dir": str(rd),
            "n_samples": int(len(tr.t)),
            "duration_s": round(float(tr.t[-1] - tr.t[0]), 1),
            "nsys_windows": {k: [round(a, 3), round(b, 3)] for k, (a, b) in tr.windows.items()},
            "bench_spans_reconstructed": {k: [round(a, 1), round(b, 1)]
                                          for k, (a, b) in spans.items()},
        }

    # ---------------- span metrics ----------------
    res["spans"] = {}
    for key, (rd, tr, df, spans) in runs.items():
        res["spans"][key] = {}
        for tag, (a, b) in sorted(tr.windows.items()):
            m = span_metrics(tr, df, a, b, f"{tag}_nsys")
            if m:
                res["spans"][key][f"{tag}_nsys"] = m
        for tag, (a, b) in sorted(spans.items()):
            if tag == "warmup":
                continue
            m = span_metrics(tr, df, a, b, f"{tag}_bench")
            if m:
                res["spans"][key][f"{tag}_bench"] = m
            if b - a > 200:
                m = span_metrics(tr, df, a + 90, b - 20, f"{tag}_steady")
                if m:
                    res["spans"][key][f"{tag}_steady"] = m
        m = span_metrics(tr, df, tr.t[0], tr.t[-1], "full_run")
        if m:
            res["spans"][key]["full_run"] = m

    # ---------------- PDN ----------------
    res["pdn"] = {}
    pdn_spans = {
        "heavy": ["q150_nsys", "decode_nsys", "prefill_nsys",
                  "q150_bench", "q150_steady", "prefill_steady", "decode_steady"],
        "light": ["q30_nsys", "q60_nsys", "q90_nsys", "prefill_nsys", "decode_nsys",
                  "q30_steady", "q60_bench", "q90_bench", "prefill_steady",
                  "decode_steady"],
    }
    for key, tags in pdn_spans.items():
        rd, tr, df, spans = runs[key]
        res["pdn"][key] = {}
        for tag in tags:
            s = res["spans"][key].get(tag)
            if not s:
                continue
            res["pdn"][key][tag] = pdn_table(tr, s["t0"], s["t1"])

    res["pdn_defaults"] = {
        "segment_r_ohm": {"die": pdn.SegmentR().die, "pkg": pdn.SegmentR().pkg,
                          "board": pdn.SegmentR().board},
        "stack": {"n_stack": pdn.DEFAULT_STACK.n_stack,
                  "v_core": pdn.DEFAULT_STACK.v_core,
                  "link_length_ratio": pdn.DEFAULT_STACK.link_length_ratio,
                  "r_link_ohm": pdn.DEFAULT_STACK.r_link_eff,
                  "eta_balancer": pdn.DEFAULT_STACK.eta_balancer,
                  "eta_front_end_interpolated_mode": pdn.DEFAULT_STACK.eta_front_end,
                  "balancer_p_max_w": pdn.DEFAULT_STACK.balancer_p_max},
    }

    (out / "heavy_analysis.json").write_text(json.dumps(res, indent=1))

    # ---------------- console summary ----------------
    print("=" * 78)
    print("UTILIZATION  (H200 NVL rated 600 W/GPU)")
    print("=" * 78)
    hdr = f"{'span':<26}{'mean/GPU':>10}{'%rated':>8}{'range':>16}{'peak':>8}{'MAD':>8}{'spread':>8}"
    for key in ("heavy", "light"):
        print(f"\n-- {key} ({runs[key][0].name}) --")
        print(hdr)
        for tag, s in res["spans"][key].items():
            lo, hi = s["per_gpu_mean_range_w"]
            print(f"{tag:<26}{s['stack_mean_w']:>10.1f}{s['util_of_rated_pct']:>8.1f}"
                  f"{f'{lo:.0f}-{hi:.0f}':>16}{s['peak_gpu_inst_w']:>8.0f}"
                  f"{s['mad_w']:>8.2f}{s['spread_w'].get('mean', 0):>8.1f}")

    print("\n" + "=" * 78)
    print("IMBALANCE SCALING")
    print("=" * 78)
    print(f"{'span':<26}{'mean W':>9}{'MAD W':>8}{'MAD %':>8}{'static%':>9}"
          f"{'cold':>6}{'hot':>5}{'dTemp':>7}{'r(T,P)':>8}")
    for key in ("heavy", "light"):
        print(f"-- {key} --")
        for tag, s in res["spans"][key].items():
            rt = s["r_temp_vs_power"]
            rt_s = "n/a" if rt is None else f"{rt:+.2f}"
            print(f"{tag:<26}{s['stack_mean_w']:>9.1f}{s['mad_w']:>8.2f}"
                  f"{s['mad_pct_of_mean']:>8.2f}{100*s['static_share']:>9.0f}"
                  f"{s['coldest_gpu']:>6}{s['hottest_gpu']:>5}"
                  f"{s['temp_c_spread']:>7.1f}{rt_s:>8}")

    print("\n" + "=" * 78)
    print("STATIC OFFSETS (W, deviation from stack mean, time-averaged)")
    print("=" * 78)
    for key in ("heavy", "light"):
        print(f"-- {key} --   " + "  ".join(f"gpu{g}" for g in runs[key][1].gpus))
        for tag, s in res["spans"][key].items():
            print(f"{tag:<26}" + " ".join(f"{v:+6.1f}" for v in s["static_offset_w"].values()))

    print("\n" + "=" * 78)
    print("PDN: stack vs conventional, loss reduction")
    print("=" * 78)
    for key in ("heavy", "light"):
        for tag, modes in res["pdn"].get(key, {}).items():
            mw = res["spans"][key][tag]["stack_mean_w"]
            print(f"\n{key}/{tag}  ({mw:.0f} W/GPU, "
                  f"{res['spans'][key][tag]['util_of_rated_pct']:.0f} % rated)")
            for mode, tab in modes.items():
                cells = []
                for name, v in tab.items():
                    if name.startswith("_"):
                        continue
                    cells.append(f"{name}: {100*v['loss_reduction']:+5.1f}%")
                sc = tab["_stack_common"]
                print(f"  {mode:<13} " + "  ".join(cells))
                print(f"  {'':<13} balancer p99 shunt {sc['balancer_shunt_p99_w']:.0f} W "
                      f"(util {100*sc['balancer_util_p99']:.0f} % of 250 W), "
                      f"imbalance frac {100*sc['imbalance_fraction']:.2f} %, "
                      f"eta_FE {100*sc['eta_front_end_eff']:.2f} %")

    print(f"\nwrote {out}/heavy_analysis.json")
    return res, runs


if __name__ == "__main__":
    main()
