#!/usr/bin/env python3
"""Where the per-GPU power imbalance comes from, as a variance budget.

Usage: fig_imbalance_budget.py [--refresh]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import fig_style as S
from vstack.kernels import class_activity_bins
from vstack.traces import PowerTrace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ART = ROOT / "artifacts"
RES = ROOT / "results" / "power_analysis"
CACHE = RES / "imbalance_budget.json"

CAL_W = {"nccl": 2645.0, "gemm": 2645.0, "attn": 2645.6, "triton": 2645.0,
         "other": 401.4}

TOPOLOGY_SHARE = 0.75

BARS = [
    ("prefill", "dsv4pro_heavy2", "prefill", "dsv4pro_heavy2/prefill"),
    ("decode", "dsv4pro_heavy3", "decode", "dsv4pro_heavy3/decode"),
    ("q90", "dsv4pro_tp8", "q90", "dsv4pro_tp8/q90"),
]

CATS = [
    ("skew", "collective phase skew", "#b5623a", "white"),
    ("topology", "NCCL ring topology", "#6f8599", S.INK),
    ("device", "device / slot", "#c4ab7d", S.INK),
    ("compute", "divergent compute work", "#e6e0d2", S.INK),
]


def dc_offsets(run: str, tag: str) -> np.ndarray:
    """Per-GPU deviation of the window-mean power, in watts."""
    w = PowerTrace.load(ART / run).window(tag)
    off = w.deviation().mean(axis=0)
    return off - off.mean()


def compute_offsets(run: str, tag: str) -> np.ndarray:
    """Per-GPU deviation of the priced kernel activity mean, in watts."""
    path = ART / run / f"kernels_{run}_{tag}.csv.gz"
    _, act, _, classes = class_activity_bins(path, bin_ms=50.0)
    w_vec = np.array([CAL_W[c] for c in classes])
    per_gpu = (act * w_vec[None, None, :]).sum(axis=2).mean(axis=0)
    return per_gpu - per_gpu.mean()


def budget(refresh: bool = False) -> dict:
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())

    cupti = json.loads(
        (RES / "transient_cupti" / "transient_cupti.json").read_text())["windows"]
    out = {}
    for label, run, tag, ckey in BARS:
        dc = dc_offsets(run, tag)
        comp = compute_offsets(run, tag)
        ac_rms = cupti[ckey]["sizing"]["differential_w"]["rms"]

        dc_var = float((dc ** 2).mean())
        comp_var = float((comp ** 2).mean())
        comp_var = min(comp_var, dc_var)
        rem = dc_var - comp_var
        out[label] = {
            "run": run, "tag": tag,
            "dc_rms_w": dc_var ** 0.5,
            "ac_rms_w": ac_rms,
            "var": {
                "skew": ac_rms ** 2,
                "topology": TOPOLOGY_SHARE * rem,
                "device": (1.0 - TOPOLOGY_SHARE) * rem,
                "compute": comp_var,
            },
        }
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(out, indent=1))
    return out


def alias_note() -> str:
    a = json.loads((RES / "dsv4pro_gpm_gpm" / "meter_alias.json").read_text())["tags"]
    lo = min(1 - v["model_in_band_w2"] / v["measured_w2"] for v in a.values())
    return (f"NVML's own per-sample differential is excluded: {100*lo:.1f}–"
            f"99.98 % of it is the per-GPU read stagger aliasing the\n"
            f"common-mode swing, not imbalance (63–667 W$^2$ measured against "
            f"0.08–0.26 W$^2$ of real in-band differential).")


def draw_budget(ax, data: dict, panel: str | None = None,
                legend_y: float = -0.22):
    """The budget as a 100 % stacked bar, into an axes the caller owns."""
    labels = [b[0] for b in BARS]
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for key, name, face, ink in CATS:
        share = np.array([100 * data[l]["var"][key] / sum(data[l]["var"].values())
                          for l in labels])
        ax.bar(x, share, 0.66, bottom=bottom, label=name, facecolor=face,
               edgecolor=S.INK, linewidth=S.stroke(0.9))
        for xi, (s_, b) in enumerate(zip(share, bottom)):
            if s_ >= 9.0:
                ax.text(xi, b + s_ / 2, f"{s_:.0f}%", ha="center", va="center",
                        fontsize=S.BASE_PT, color=ink)
        bottom += share

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("share of imbalance (%)")
    S.despine(ax)
    if panel:
        ax.set_title(panel, loc="left", fontsize=S.BASE_PT)
    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, legend_y),
              ncol=2, fontsize=S.SMALL_PT)


def figure(data: dict, out_name: str = "fig_imbalance_budget"):
    """Standalone copy of the panel, for slides and for checking it alone."""
    import matplotlib.pyplot as plt

    S.use_style()
    fig, ax = plt.subplots(figsize=(S.COL, 2.6), layout="constrained")
    draw_budget(ax, data)
    return S.save(fig, out_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true",
                    help="re-read the kernel logs instead of the cached budget")
    args = ap.parse_args()

    data = budget(args.refresh)
    for label, v in data.items():
        tot = sum(v["var"].values())
        parts = "  ".join(f"{k} {100*x/tot:5.1f}%" for k, x in v["var"].items())
        print(f"{label:16s} ({v['run']}/{v['tag']})  DC {v['dc_rms_w']:5.2f} W rms  "
              f"AC {v['ac_rms_w']:6.2f} W rms")
        print(f"{'':16s}  {parts}")
    print()
    print(alias_note().replace("\n", " ").replace("$^2$", "^2"))
    figure(data)


if __name__ == "__main__":
    main()
