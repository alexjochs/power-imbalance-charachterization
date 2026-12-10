#!/usr/bin/env python3
"""Figure 1: how the node is powered, and what the stack has to balance. Figure 1b: how the node talks to itself.

Usage (from pdn_circuit_code/):  ../.venv/bin/python fig_topology.py
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

from fig_imbalance_budget import budget, draw_budget
from fig_style import (BASE_PT, BOLD, COL, GREY_DARK, GREY_FAINT, GREY_LIGHT,
                       GREY_MID, INK, RES, ROLE_FACE, ROLE_HATCH, SMALL_PT,
                       save, stroke, use_style)

PERM = json.load(open(RES / "dsv4pro_perm" / "perm_analysis.json"))

SOCKET_OF = {g: (0 if g < 4 else 1) for g in range(8)}

CLUSTER_NAME = {
    "island_0_3": "NVLink island (4-way)",
    "pair_5_6": "NVLink pair",
    "pcie_only": "PCIe only",
}

ROLE_LW = {"rx+tx": 1.7, "rx": 0.9, "tx": 0.9, "–": 0.9}

N_GPU = 8
V_BUS = 12.0     # board bus, as fed to the PCIe card
V_CORE = 0.85    # per-GPU core rail
V_STACK = N_GPU * V_CORE                  # 6.8 V across the column
RATIO_CONV = V_BUS / V_CORE               # 14 : 1 per GPU, conventional
RATIO_STACK = V_BUS / V_STACK             # 1.8 : 1 for the whole node, stacked

PITCH = 4.9          # one GPU row
BOX_H, BAL_H = 3.3, 3.3
Y_NODE0 = 8.5
Y_FE = (49.4, 60.0)
Y_HEAD = (57.3, 53.9, 51.3)
Y_BUS, Y_TITLE = 62.0, 68.4
Y_GND = 6.5
Y_BOT = 4.9
SPAN_PDN = 70.1      # panel (a)/(b) top edge in x-units

AX_BUS, AX_GND = 7.0, 53.0       # (a) supply and ground rails
A_CONV, A_GPU = (12.0, 25.0), (30.0, 50.0)
X_SEP = 57.3                     # rule between the two circuits
DETAIL_W = 18.0
BX_BAL, BX_MID = 67.0, 77.0      # balancer ladder rail, series link
B_BAL, B_GPU, B_FE = (61.6, 71.0), (74.0, 94.0), (72.0, 96.0)


def parse_chain(chain: str) -> list[list[int]]:
    """"0 -> 2 -> 1 -> 3; 5 -> 6" -> [[0, 2, 1, 3], [5, 6]]."""
    return [[int(g) for g in seg.split("->")] for seg in chain.split(";")]


def ring_order(chain: str, off_link: list[int]) -> list[int]:
    """Ring order of the eight devices."""
    segments = parse_chain(chain)
    spare = sorted(off_link, key=lambda g: SOCKET_OF[g])
    order: list[int] = []
    for i, seg in enumerate(segments):
        order += seg
        if i < len(spare):
            order.append(spare[i])
    return order + spare[len(segments):]


def roles(chain: str) -> dict[int, str]:
    """What each device does with NVLink traffic in the ring."""
    role = {g: "–" for g in range(8)}
    for seg in parse_chain(chain):
        for i, g in enumerate(seg):
            has_rx, has_tx = i > 0, i < len(seg) - 1
            role[g] = "rx+tx" if has_rx and has_tx else ("rx" if has_rx else "tx")
    return role


def bracket(ax, x0, x1, y, depth, text, color=INK):
    ax.plot([x0, x0, x1, x1], [y + depth, y, y, y + depth], color=color,
            lw=stroke(0.6), solid_joinstyle="miter", zorder=2)
    ax.text((x0 + x1) / 2, y - 1.2, text, ha="center", va="top",
            fontsize=SMALL_PT, color=color)


def wire(ax, xs, ys, color=INK, lw=0.6, zorder=2):
    ax.plot(xs, ys, color=color, lw=stroke(lw), zorder=zorder,
            solid_joinstyle="miter")


def block(ax, span, yc, h, face="white"):
    """A component: white for silicon, grey for a power-conversion stage."""
    ax.add_patch(Rectangle((span[0], yc - h / 2), span[1] - span[0], h,
                           facecolor=face, edgecolor=INK, lw=stroke(0.7), zorder=4))


def ground(ax, x, y, w=2.8):
    for i in range(3):
        half = w * (1 - 0.32 * i) / 2
        wire(ax, [x - half, x + half], [y - 0.7 * i] * 2, lw=0.7, zorder=3)


def label(ax, x, y, text, ha="center", size=SMALL_PT, color=INK):
    ax.text(x, y, text, ha=ha, va="center", fontsize=size, color=color,
            zorder=6)


def draw_conventional(ax, nodes, rows):
    """(a) One 12 V to 0.85 V converter per GPU; every GPU returns to ground."""
    wire(ax, [AX_BUS] * 2, [Y_BUS, rows[0]])
    wire(ax, [AX_GND] * 2, [rows[-1], Y_GND])
    wire(ax, [AX_BUS - 3.0, AX_BUS + 14.0], [Y_BUS] * 2, lw=1.0)
    label(ax, AX_BUS + 5.5, Y_BUS + 2.6, f"{V_BUS:.0f} V bus")

    for yc in rows:
        wire(ax, [AX_BUS, A_CONV[0]], [yc, yc])
        block(ax, A_CONV, yc, BOX_H, face=GREY_FAINT)
        label(ax, sum(A_CONV) / 2, yc, "VRM")
        wire(ax, [A_CONV[1], A_GPU[0]], [yc, yc])
        block(ax, A_GPU, yc, BOX_H)
        label(ax, sum(A_GPU) / 2, yc, "GPU")
        wire(ax, [A_GPU[1], AX_GND], [yc, yc])
    ground(ax, AX_GND, Y_GND)

    x_mid, y_top = sum(A_CONV) / 2, rows[-1] + BOX_H / 2
    detail = (x_mid - DETAIL_W / 2, x_mid + DETAIL_W / 2)
    for x_far, x_near in zip(detail, A_CONV):
        wire(ax, [x_far, x_near], [Y_FE[0], y_top], color=GREY_MID, lw=0.5,
             zorder=1)
    block(ax, detail, sum(Y_FE) / 2, Y_FE[1] - Y_FE[0], face=GREY_FAINT)
    label(ax, x_mid, Y_HEAD[0], "VRM", size=BASE_PT)
    label(ax, x_mid, Y_HEAD[1], f"{V_BUS:.0f} \u2192 {V_CORE} V")
    label(ax, x_mid, Y_HEAD[2], f"{RATIO_CONV:.0f} : 1")


def draw_stacked(ax, nodes, rows):
    """(b) One front-end stage, eight 0.85 V domains in series, one balancer each."""
    x_fe = sum(B_FE) / 2
    wire(ax, [x_fe] * 2, [Y_BUS, Y_FE[1]])
    wire(ax, [x_fe - 8.5, x_fe + 8.5], [Y_BUS] * 2, lw=1.0)
    label(ax, x_fe, Y_BUS + 2.6, f"{V_BUS:.0f} V bus")
    block(ax, B_FE, sum(Y_FE) / 2, Y_FE[1] - Y_FE[0], face=GREY_FAINT)
    label(ax, x_fe, Y_HEAD[0], "front end VRM", size=BASE_PT)
    label(ax, x_fe, Y_HEAD[1], f"{V_BUS:.0f} \u2192 {V_STACK:.1f} V")
    label(ax, x_fe, Y_HEAD[2], f"{RATIO_STACK:.1f} : 1")

    wire(ax, [BX_MID] * 2, [Y_GND, rows[0] - BOX_H / 2])
    wire(ax, [BX_MID] * 2, [rows[-1] + BOX_H / 2, Y_FE[0]])
    for k, yc in enumerate(rows):
        if k:
            wire(ax, [BX_MID] * 2, [rows[k - 1] + BOX_H / 2, yc - BOX_H / 2])
        block(ax, B_GPU, yc, BOX_H)
        label(ax, sum(B_GPU) / 2, yc, "GPU")
    ground(ax, BX_MID, Y_GND)

    wire(ax, [BX_BAL] * 2, [nodes[0], nodes[-1]])
    for yc in rows:
        block(ax, B_BAL, yc, BAL_H, face=GREY_FAINT)
        label(ax, sum(B_BAL) / 2, yc, "IVR")
    for y in nodes:
        wire(ax, [BX_BAL, BX_MID], [y, y])


def draw_pdn(ax):
    """Panels (a) and (b): two ways from the 12 V bus to eight 0.85 V rails."""
    nodes = [Y_NODE0 + k * PITCH for k in range(N_GPU + 1)]
    rows = [(a + b) / 2 for a, b in zip(nodes[:-1], nodes[1:])]

    wire(ax, [X_SEP] * 2, [Y_BOT + 0.5, Y_BUS + 1.5], color=GREY_LIGHT, zorder=0)
    draw_conventional(ax, nodes, rows)
    draw_stacked(ax, nodes, rows)
    # Each title is flush with the left edge of the circuit it names.
    label(ax, 4.0, Y_TITLE, "(a) conventional", ha="left", size=BASE_PT)
    label(ax, B_BAL[0], Y_TITLE, "(b) voltage-stacked", ha="left", size=BASE_PT)


def draw_ring(ax, span):
    """Figure 1b: the eight devices in NCCL ring order, on the link fabric."""
    chain = PERM["nvlink"]["heavy"]["chain"]
    off_link = PERM["nvlink"]["heavy"]["gpus_without_nvlink_traffic"]
    order = ring_order(chain, off_link)
    role = roles(chain)
    topo = {int(g): t for g, t in PERM["topology"].items()}
    nvlink_hops = {(a, b) for seg in parse_chain(chain)
                   for a, b in zip(seg[:-1], seg[1:])}

    r = 4.2
    y_node, y_wrap = 31.0, 44.0
    xs = {g: 7.0 + i * 12.28 for i, g in enumerate(order)}

    for a, b in zip(order[:-1], order[1:]):
        on_nvlink = (a, b) in nvlink_hops
        ax.add_patch(FancyArrowPatch(
            (xs[a] + r, y_node), (xs[b] - r, y_node), arrowstyle="-|>",
            mutation_scale=6 * BOLD, lw=stroke(1.0 if on_nvlink else 0.7),
            color=INK if on_nvlink else GREY_DARK,
            linestyle="-" if on_nvlink else (0, (2.0, 1.5)),
            zorder=3, shrinkA=1.2, shrinkB=1.2))

    # the ring closes from the last device back to the first, over PCIe
    x_last, x_first = xs[order[-1]], xs[order[0]]
    ax.plot([x_last, x_last, x_first], [y_node + r, y_wrap, y_wrap],
            color=GREY_DARK, lw=stroke(0.7), ls=(0, (2.0, 1.5)), zorder=2,
            solid_joinstyle="miter")
    ax.add_patch(FancyArrowPatch(
        (x_first, y_wrap), (x_first, y_node + r), arrowstyle="-|>",
        mutation_scale=6 * BOLD, lw=stroke(0.7), color=GREY_DARK,
        linestyle=(0, (2.0, 1.5)),
        zorder=2, shrinkA=0, shrinkB=0))
    ax.text(50, y_wrap - 1.3, "NCCL all-reduce ring",
            ha="center", va="top", fontsize=SMALL_PT, color=GREY_DARK)

    for g in order:
        ax.add_patch(plt.Circle((xs[g], y_node), r,
                                facecolor=ROLE_FACE[role[g]],
                                edgecolor=INK, lw=0.0,
                                hatch=ROLE_HATCH[role[g]], zorder=4))
        ax.add_patch(plt.Circle((xs[g], y_node), r, facecolor="none",
                                edgecolor=INK, lw=stroke(0.9), zorder=5))
        ax.text(xs[g], y_node, str(g), ha="center", va="center",
                fontsize=BASE_PT, zorder=6,
                bbox=dict(boxstyle="circle,pad=0.12", facecolor="white",
                          edgecolor="none"))
        ax.text(xs[g], y_node - r - 1.4, role[g], ha="center", va="top",
                fontsize=SMALL_PT,
                color=INK if role[g] == "rx+tx" else GREY_MID)

    runs: list[tuple[str, list[int]]] = []
    for g in order:
        if runs and runs[-1][0] == topo[g]:
            runs[-1][1].append(g)
        else:
            runs.append((topo[g], [g]))
    for kind, members in runs:
        bracket(ax, xs[members[0]] - r - 1.0, xs[members[-1]] + r + 1.0,
                15.0, 3.0, CLUSTER_NAME[kind])
    for sock in (0, 1):
        members = [g for g in order if SOCKET_OF[g] == sock]
        bracket(ax, xs[members[0]] - r - 1.0, xs[members[-1]] + r + 1.0,
                6.2, 2.6, f"CPU socket {sock}", color=GREY_MID)


def main() -> None:
    use_style()
    h_pdn = (SPAN_PDN - Y_BOT) * COL / 100.0
    h_legend, h_ticks, h_plot, h_title = 0.33, 0.15, 1.10, 0.17
    h_budget = h_legend + h_ticks + h_plot + h_title
    gap = 0.02
    height = h_pdn + gap + h_budget

    fig = plt.figure(figsize=(COL, height))
    ax_pdn = fig.add_axes([0, (h_budget + gap) / height, 1, h_pdn / height])
    ax_pdn.set_xlim(0, 100)
    ax_pdn.set_ylim(Y_BOT, SPAN_PDN)
    ax_pdn.axis("off")
    draw_pdn(ax_pdn)

    ax_bud = fig.add_axes([0.13, (h_legend + h_ticks) / height,
                           0.83, h_plot / height])
    draw_budget(ax_bud, budget(), legend_y=-0.13)
    fig.text(0.04, (h_legend + h_ticks + h_plot + 0.09) / height,
             "(c) composition of the imbalance", ha="left", va="baseline",
             fontsize=BASE_PT)
    save(fig, "fig1_topology")

    y_lo, y_hi = 1.6, 45.6
    h_ring = (y_hi - y_lo) * COL / 100.0
    fig = plt.figure(figsize=(COL, h_ring))
    ax_ring = fig.add_axes([0, 0, 1, 1])
    ax_ring.set_xlim(0, 100)
    ax_ring.set_ylim(y_lo, y_hi)
    ax_ring.axis("off")
    draw_ring(ax_ring, y_hi - y_lo)
    save(fig, "fig1b_ring")


if __name__ == "__main__":
    main()
