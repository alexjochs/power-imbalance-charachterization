#!/usr/bin/env python3
"""Power overhead of nsys GPU-metrics sampling versus sampling rate.

Usage: analyze_gpm_overhead.py RUN_DIR [OUT_DIR]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SETTLE_S = 3.0
TAIL_S = 0.5


def main(run_dir: str, out_dir: str | None = None):
    run = Path(run_dir)
    out = Path(out_dir) if out_dir else Path("../results/power_analysis/gpm_overhead")
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(run / "power.csv")
    col = "power_w_inst" if p["power_w_inst"].notna().mean() > 0.99 else "power_w"
    segs = json.load(open(run / "segments.json"))["runs"]
    rows = []
    for r in segs:
        for s in r["segments"]:
            lo, hi = s["t_start"] + SETTLE_S, s["t_stop"] - TAIL_S
            w = p[(p.t_wall >= lo) & (p.t_wall < hi)]
            for g, d in w.groupby("gpu"):
                rows.append({"config": r["label"], "segment": s["name"], "gpu": g,
                             "power_w": d[col].mean(), "sm_mhz": d.sm_mhz.mean(),
                             "temp_c": d.temp_c.mean(), "util": d.util_gpu.mean(),
                             "n": len(d), "dur_s": hi - lo})
    df = pd.DataFrame(rows)
    df.to_csv(out / "gpm_overhead_segments.csv", index=False)
    piv = df.pivot_table(index=["config"], columns=["segment", "gpu"], values="power_w")
    order = [c for c in ["nonsys", "cudatrace", "gpm100", "gpm1k", "gpm10k",
                         "gpm10k_only", "gpm1k_only", "nonsys_end"] if c in piv.index]
    piv = piv.reindex(order)
    print("mean power per GPU, W (settled)")
    print(piv.round(1).to_string())
    base = piv.loc["nonsys"]
    delta = piv - base
    print("\noverhead vs plain run, W")
    print(delta.round(1).to_string())
    # per configuration, averaged over GPUs, per segment
    summ = df.groupby(["config", "segment"]).agg(power_w=("power_w", "mean"),
                                                 temp_c=("temp_c", "mean")).unstack("segment")
    summ = summ.reindex(order)
    print("\nGPU-mean power per segment, W")
    print(summ["power_w"].round(1).to_string())
    res = {"column": col, "settle_s": SETTLE_S, "tail_s": TAIL_S,
           "power_w": {c: summ["power_w"].loc[c].round(2).to_dict() for c in order},
           "temp_c": {c: summ["temp_c"].loc[c].round(2).to_dict() for c in order},
           "overhead_w_vs_nonsys": {c: (summ["power_w"].loc[c] - summ["power_w"].loc["nonsys"]).round(2).to_dict()
                                    for c in order}}
    json.dump(res, open(out / "gpm_overhead.json", "w"), indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
