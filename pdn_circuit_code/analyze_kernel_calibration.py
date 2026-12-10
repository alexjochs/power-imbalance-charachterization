#!/usr/bin/env python3
"""Measure per-kernel-*name* power prices from the real-kernel calibration run.

Usage: analyze_kernel_calibration.py CAL_DIR [OUT_DIR] [--synthetic CAL_JSON]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from vstack.kernels import load_kernels, session_epoch_s, H200_MAX_THREADS
from vstack.traces import PowerTrace

NVML_LAG_S = 0.10
SETTLE_S = 4.0
TAIL_S = 0.5        # dropped before each segment stop


def segment_activity(cal_dir: Path, segs):
    """Per-segment busy and occupancy-weighted busy seconds, by kernel name."""
    epoch = session_epoch_s(cal_dir / "kernels_kernel_cal_all.meta.json")
    bounds = [(s["name"], s["t_start"] + SETTLE_S, s["t_stop"] - TAIL_S)
              for s in segs]
    starts = np.array([b[1] for b in bounds])
    busy = {s["name"]: collections.Counter() for s in segs}
    occ = {s["name"]: collections.Counter() for s in segs}
    for _, s_ns, dur_ns, threads, name in load_kernels(
            cal_dir / "kernels_kernel_cal_all.csv.gz"):
        t = epoch + s_ns / 1e9
        i = int(np.searchsorted(starts, t) - 1)
        if i < 0:
            continue
        seg, _, hi = bounds[i]
        if t < hi:
            d = dur_ns / 1e9
            busy[seg][name] += d
            occ[seg][name] += d * min(threads / H200_MAX_THREADS, 1.0)
    return busy, occ


def segment_power(cal_dir: Path, segs):
    trace = PowerTrace.load(cal_dir)
    if len(trace.gpus) != 1:
        raise SystemExit(f"expected a single-GPU calibration, got {trace.gpus}")
    t = trace.t + NVML_LAG_S
    out = {}
    for s in segs:
        m = (t >= s["t_start"] + SETTLE_S) & (t <= s["t_stop"] - TAIL_S)
        p = trace.power[m, 0]
        out[s["name"]] = (float(p.mean()), float(p.std()), int(m.sum()))
    return out, trace


def build_rows(segs, busy, occ, power):
    rows = []
    for s in segs:
        name = s["name"]
        dur = (s["t_stop"] - TAIL_S) - (s["t_start"] + SETTLE_S)
        b = busy[name]
        tot_busy = sum(b.values())
        dom, dom_busy = (b.most_common(1) or [(None, 0.0)])[0]
        rows.append({
            "segment": name,
            "duration_s": dur,
            "power_w": power[name][0],
            "power_sd_w": power[name][1],
            "n_samples": power[name][2],
            "kernel": dom,
            "purity": dom_busy / tot_busy if tot_busy > 0 else float("nan"),
            "busy": tot_busy / dur,
            "occ": sum(occ[name].values()) / dur,
            "mean_occupancy": (occ[name][dom] / dom_busy) if dom_busy > 0
                              else float("nan"),
        })
    return rows


def global_weight_residual(rows, basis):
    steady = [r for r in rows if r["kernel"] is not None
              and not r["segment"].startswith(("idle", "burst"))]
    idle = idle_floor(rows)[0]
    a = np.array([r[basis] for r in steady])
    b = np.array([r["power_w"] - idle for r in steady])
    w = float(a @ b / (a @ a))
    resid = a * w - b
    return w, float(np.abs(resid).max()), [
        {"segment": r["segment"], "residual_w": float(v)}
        for r, v in zip(steady, resid)]


def idle_floor(rows):
    idles = [r["power_w"] for r in rows if r["segment"].startswith("idle")]
    return float(np.mean(idles)), float(np.min(idles)), float(np.max(idles))


def burst_check(rows, cal_dir, segs, prices_busy, idle_w):
    """Reconstruct the marlin burst segments from the busy-time price."""
    epoch = session_epoch_s(cal_dir / "kernels_kernel_cal_all.meta.json")
    bursts = [s for s in segs if s["name"].startswith("burst_")]
    if not bursts:
        return []
    out = []
    by_seg = {r["segment"]: r for r in rows}
    for s in bursts:
        r = by_seg[s["name"]]
        price = prices_busy.get(r["kernel"], {}).get("dense")
        if price is None:
            continue
        out.append({
            "segment": s["name"],
            "kernel": r["kernel"],
            "measured_mean_w": r["power_w"],
            "predicted_mean_w": idle_w + price * r["busy"],
            "ratio": (idle_w + price * r["busy"]) / r["power_w"],
        })
    return out


def figure(out_path, rows, idle_w):
    import matplotlib.pyplot as plt
    from vstack import plots

    steady = [r for r in rows if not r["segment"].startswith(("idle", "burst"))]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")

    ax = axes[0]
    x = np.arange(len(steady))
    ax.bar(x - 0.2, [(r["power_w"] - idle_w) / r["busy"] for r in steady],
           width=0.4, color=plots.BLUE, label="per unit busy time")
    ax.bar(x + 0.2, [(r["power_w"] - idle_w) / r["occ"] for r in steady],
           width=0.4, color=plots.ORANGE, label="per unit occupancy-weighted")
    ax.set_xticks(x)
    ax.set_xticklabels([r["segment"] for r in steady], rotation=40,
                       ha="right", fontsize=6.5)
    ax.set_ylabel("W per unit activity")
    ax.set_title("Measured price by activity basis", loc="left", fontsize=9)
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.bar(x, [r["power_w"] for r in steady], color=plots.BLUE)
    ax.axhline(idle_w, color=plots.ORANGE, ls="--", lw=1.0,
               label=f"idle floor {idle_w:.0f} W")
    for i, r in enumerate(steady):
        ax.text(i, r["power_w"], f"{r['busy']:.2f}", ha="center", va="bottom",
                fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels([r["segment"] for r in steady], rotation=40,
                       ha="right", fontsize=6.5)
    ax.set_ylabel("segment mean power (W)")
    ax.set_title("Segment power (label = busy fraction)", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cal_dir")
    ap.add_argument("out_dir", nargs="?", default=None)
    ap.add_argument("--synthetic", default=None,
                    help="calibration.json from analyze_calibration.py, for the "
                         "cross-run check on the dense GEMM weight")
    args = ap.parse_args()

    cal_dir = Path(args.cal_dir)
    out_dir = Path(args.out_dir) if args.out_dir else cal_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    segs = json.loads((cal_dir / "segments.json").read_text())["segments"]
    busy, occ = segment_activity(cal_dir, segs)
    power, _ = segment_power(cal_dir, segs)
    rows = build_rows(segs, busy, occ, power)

    idle_w, idle_lo, idle_hi = idle_floor(rows)
    print(f"idle floor {idle_w:.1f} W  (cold {idle_lo:.1f}, warm {idle_hi:.1f})\n")

    print(f"{'segment':<27}{'P(W)':>7}{'sd':>6}{'-idle':>8}{'busy':>7}{'occ':>7}"
          f"{'W/busy':>8}{'W/occ':>8}{'pure':>6}{'kOcc':>6}")
    for r in rows:
        wb = (r["power_w"] - idle_w) / r["busy"] if r["busy"] > 1e-3 else np.nan
        wo = (r["power_w"] - idle_w) / r["occ"] if r["occ"] > 1e-3 else np.nan
        print(f"{r['segment']:<27}{r['power_w']:7.1f}{r['power_sd_w']:6.1f}"
              f"{r['power_w'] - idle_w:8.1f}{r['busy']:7.3f}{r['occ']:7.3f}"
              f"{wb:8.1f}{wo:8.1f}{r['purity']:6.3f}{r['mean_occupancy']:6.3f}")

    # Per-kernel-name prices, keyed by name then launch shape.
    prices = {}
    for r in rows:
        if r["segment"].startswith(("idle", "burst")) or r["kernel"] is None:
            continue
        shape = ("skinny" if r["segment"].endswith("_skinny")
                 else "dense" if r["segment"].endswith("_dense") else "dense")
        entry = prices.setdefault(r["kernel"], {})
        entry[shape] = {
            "w_per_busy": float((r["power_w"] - idle_w) / r["busy"]),
            "w_per_occ": float((r["power_w"] - idle_w) / r["occ"]),
            "mean_occupancy": float(r["mean_occupancy"]),
            "segment": r["segment"],
            "busy_fraction": float(r["busy"]),
            "purity": float(r["purity"]),
        }

    print("\nper-kernel-name prices (W per unit busy time):")
    for name, shapes in prices.items():
        for shape, v in shapes.items():
            print(f"  {name[:44]:<44} {shape:<7} {v['w_per_busy']:7.1f} W"
                  f"   mean occupancy {v['mean_occupancy']:.3f}")

    wb, rb, resid_b = global_weight_residual(rows, "busy")
    wo, ro, resid_o = global_weight_residual(rows, "occ")
    print(f"\nsingle global weight across the isolated workloads:")
    print(f"  busy time            {wb:7.1f} W/unit, max residual {rb:6.1f} W")
    print(f"  occupancy-weighted   {wo:7.1f} W/unit, max residual {ro:6.1f} W")

    cross = None
    if args.synthetic:
        syn = json.loads(Path(args.synthetic).read_text())
        gemm_occ = syn["weights_w"].get("gemm")
        dense = prices.get("nvjet_sm90_tst_256x128_64x4_1x2_h_bz_coopA_NNT", {})
        tg = dense.get("dense")
        cross = {
            "synthetic_gemm_w_per_occ": gemm_occ,
            "synthetic_idle_w": syn.get("idle_w"),
            "kernel_cal_torch_gemm_dense_w_per_occ":
                tg["w_per_occ"] if tg else None,
            "kernel_cal_torch_gemm_dense_w_per_busy":
                tg["w_per_busy"] if tg else None,
            "kernel_cal_idle_w": idle_w,
        }
        print(f"\ncross-run check against {args.synthetic}:")
        print(f"  synthetic gemm  {gemm_occ:.0f} W/unit occupancy-weighted; "
              f"kernel_cal torch_gemm_dense "
              f"{cross['kernel_cal_torch_gemm_dense_w_per_occ']:.0f}")
        print(f"  synthetic idle  {syn.get('idle_w'):.1f} W; "
              f"kernel_cal idle {idle_w:.1f} W")

    bursts = burst_check(rows, cal_dir, segs, {
        k: {s: v["w_per_busy"] for s, v in sh.items()} for k, sh in prices.items()},
        idle_w)
    if bursts:
        print("\nburst segments reconstructed from the busy-time price "
              "(held out of the price measurement):")
        for b in bursts:
            print(f"  {b['segment']:<28} measured {b['measured_mean_w']:6.1f} W  "
                  f"predicted {b['predicted_mean_w']:6.1f} W  "
                  f"ratio {b['ratio']:.3f}")

    result = {
        "source": str(cal_dir),
        "idle_w": idle_w,
        "idle_cold_w": idle_lo,
        "idle_warm_w": idle_hi,
        "settle_s": SETTLE_S,
        "tail_s": TAIL_S,
        "segments": [{k: v for k, v in r.items()} for r in rows],
        "prices": prices,
        "global_weight": {
            "busy": {"w": wb, "max_residual_w": rb, "residuals": resid_b},
            "occ": {"w": wo, "max_residual_w": ro, "residuals": resid_o},
        },
        "cross_run_check": cross,
        "burst_check": bursts,
    }
    (out_dir / "kernel_prices.json").write_text(json.dumps(result, indent=1))
    figure(out_dir / "kernel_prices.png", rows, idle_w)
    print(f"\nwrote {out_dir}/kernel_prices.json and kernel_prices.png")


if __name__ == "__main__":
    main()
