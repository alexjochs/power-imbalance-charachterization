"""Shared print style for the paper figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results" / "power_analysis"
OUT = ROOT / "paper" / "figures"
PROOF = OUT / "proof"

# Print geometry, inches.
COL = 3.52
DCOL = 7.24

# Type sizes. 7 pt is the floor; nothing in any figure is set smaller.
BASE_PT = 8.0
SMALL_PT = 7.0

BOLD = 1.5

INK = "black"
GREY_DARK = "0.28"
GREY_MID = "0.45"
GREY_LIGHT = "0.62"
GREY_FAINT = "0.89"


def stroke(w: float) -> float:
    """A line weight in points, scaled by BOLD. Use for every explicit lw."""
    return w * BOLD


ROLE_FACE = {"\u2013": "white", "tx": "white", "rx": "white", "rx+tx": "0.36"}
ROLE_HATCH = {"\u2013": "", "tx": "..", "rx": "//", "rx+tx": ""}
ROLE_LABEL = {"\u2013": "no NVLink", "tx": "tx", "rx": "rx", "rx+tx": "rx+tx"}
ROLE_ORDER = ["\u2013", "tx", "rx", "rx+tx"]


def use_style() -> None:
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIX Two Text", "STIXGeneral",
                       "DejaVu Serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Times New Roman",
        "mathtext.it": "Times New Roman:italic",
        "mathtext.bf": "Times New Roman:bold",
        # Type 42 (TrueType) embedding; Type 3 fonts are not accepted.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": BASE_PT,
        "axes.labelsize": BASE_PT,
        "axes.titlesize": BASE_PT,
        "xtick.labelsize": SMALL_PT,
        "ytick.labelsize": SMALL_PT,
        "legend.fontsize": SMALL_PT,
        "legend.frameon": False,
        "legend.borderpad": 0.2,
        "legend.handletextpad": 0.45,
        "legend.labelspacing": 0.3,
        "axes.linewidth": stroke(0.6),
        "axes.edgecolor": INK,
        "axes.grid": False,
        "grid.color": GREY_FAINT,
        "grid.linewidth": stroke(0.5),
        "lines.linewidth": stroke(0.9),
        "patch.linewidth": stroke(0.7),
        "xtick.major.width": stroke(0.6),
        "ytick.major.width": stroke(0.6),
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 600,
        "hatch.linewidth": stroke(1.1),
    })


def despine(ax, keep=("left", "bottom")) -> None:
    """Leave only the axes the reader needs to decode a value."""
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    PROOF.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{name}.pdf"
    fig.savefig(pdf)
    fig.savefig(PROOF / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote {pdf.relative_to(ROOT)}")
    return pdf
