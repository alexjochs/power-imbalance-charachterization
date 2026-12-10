#!/usr/bin/env python3
"""Figure 2: per-GPU all-reduce power is set by ring role.

Usage (from pdn_circuit_code/):  ../.venv/bin/python fig_allreduce_roles.py
"""
from __future__ import annotations

import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from fig_style import (COL, GREY_FAINT, INK, RES, ROLE_FACE, ROLE_HATCH,
                       ROLE_LABEL, ROLE_ORDER, SMALL_PT, despine, save,
                       stroke, use_style)
from fig_topology import roles

NCCL = json.load(open(RES / "nccl_cal" / "nccl_prices.json"))
PERM = json.load(open(RES / "dsv4pro_perm" / "perm_analysis.json"))

SEGMENT = "allreduce_128m"

ROLE_ORDER = ["–", "tx", "rx", "rx+tx"]
ROLE_FILL = {"–": "white", "tx": "0.84", "rx": "0.60", "rx+tx": "0.36"}
ROLE_LABEL = {"–": "no NVLink", "tx": "tx", "rx": "rx", "rx+tx": "rx+tx"}

BAR_W = 0.48


def main() -> None:
    use_style()
    seg = next(s for s in NCCL["prices"] if s["segment"] == SEGMENT)
    per_gpu = np.array(seg["per_gpu_w_per_busy"], float)
    role = roles(PERM["nvlink"]["heavy"]["chain"])
    gpus = np.arange(8)

    fig, ax = plt.subplots(figsize=(COL, 1.88), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.01)

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GREY_FAINT, lw=stroke(0.5))
    for g in gpus:
        ax.bar(g, per_gpu[g], BAR_W, facecolor=ROLE_FACE[role[g]],
               hatch=ROLE_HATCH[role[g]], edgecolor=INK, lw=stroke(0.7), zorder=3)

    keys = [Patch(facecolor=ROLE_FACE[r], hatch=ROLE_HATCH[r], edgecolor=INK,
                  lw=stroke(0.7), label=ROLE_LABEL[r]) for r in ROLE_ORDER]
    ax.legend(handles=keys, ncol=len(keys), loc="lower center",
              bbox_to_anchor=(0.5, 1.0), fontsize=SMALL_PT,
              handlelength=1.9, handleheight=1.4, handletextpad=0.35,
              columnspacing=1.0, borderaxespad=0.0)

    ax.set_xlim(-0.75, 7.75)
    ax.set_ylim(0, 30.4)
    ax.set_xticks(gpus)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel("physical GPU")
    ax.set_ylabel("power above idle (W)")
    despine(ax)
    ax.tick_params(axis="x", length=0, pad=2.0)

    save(fig, "fig2_allreduce_roles")


if __name__ == "__main__":
    main()
