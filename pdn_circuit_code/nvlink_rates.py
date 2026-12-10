"""Parse an `nvidia-smi nvlink` counter log into per-link Tx/Rx rates.

Usage
-----
    python nvlink_rates.py <counters.log> <out.csv.gz>
"""
from __future__ import annotations

import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KIB = 1024.0
GB = 1e9

_T_RE = re.compile(r"^T\s+([0-9.]+)")
_GPU_RE = re.compile(r"^GPU\s+(\d+):")
_LINK_RE = re.compile(r"Link\s+(\d+):\s+Data\s+(Tx|Rx):\s+(\d+)\s+KiB")


def parse_counter_log(path: str | Path):
    """Stream-parse the log."""
    ts: list[float] = []
    # accumulate per key as a list of (sample_index, value)
    idx: dict[tuple[int, int, str], list[int]] = {}
    val: dict[tuple[int, int, str], list[int]] = {}

    gpu = -1
    si = -1
    with open(path, "r") as f:
        for line in f:
            c = line[0]
            if c == "T":
                m = _T_RE.match(line)
                if m:
                    ts.append(float(m.group(1)))
                    si += 1
                    gpu = -1
                    continue
            if c == "G":
                m = _GPU_RE.match(line)
                if m:
                    gpu = int(m.group(1))
                    continue
            m = _LINK_RE.search(line)
            if m and gpu >= 0 and si >= 0:
                key = (gpu, int(m.group(1)), m.group(2).lower())
                if key not in idx:
                    idx[key] = []
                    val[key] = []
                idx[key].append(si)
                val[key].append(int(m.group(3)))

    n = len(ts)
    counts = {}
    for key in idx:
        arr = np.full(n, -1, dtype="int64")
        arr[np.asarray(idx[key], dtype="int64")] = np.asarray(val[key], dtype="int64")
        counts[key] = arr
    return np.asarray(ts, dtype="float64"), counts


def counters_to_rates(ts: np.ndarray, counts: dict):
    """Difference cumulative counters into per-interval rates."""
    dt = np.diff(ts)
    t_end = ts[1:]

    # active links: non-zero at some point anywhere in the run
    active: dict[int, set[int]] = {}
    for (gpu, link, _d), arr in counts.items():
        if (arr > 0).any():
            active.setdefault(gpu, set()).add(link)

    frames = []
    n_neg = 0
    n_missing = 0
    for gpu in sorted(active):
        for link in sorted(active[gpu]):
            out = {"t_wall": t_end, "dt_s": dt,
                   "gpu": np.full(len(dt), gpu, dtype="int16"),
                   "link": np.full(len(dt), link, dtype="int16")}
            for d in ("tx", "rx"):
                arr = counts.get((gpu, link, d))
                if arr is None:
                    out[f"{d}_gbps"] = np.full(len(dt), np.nan)
                    continue
                a = arr.astype("float64")
                a[arr < 0] = np.nan
                diff = np.diff(a)
                bad_missing = ~np.isfinite(diff)
                bad_neg = np.isfinite(diff) & (diff < 0)
                n_missing += int(bad_missing.sum())
                n_neg += int(bad_neg.sum())
                rate = diff * KIB / dt / GB
                rate[bad_neg] = np.nan
                out[f"{d}_gbps"] = rate
            frames.append(pd.DataFrame(out))

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["t_wall", "dt_s", "gpu", "link", "tx_gbps", "rx_gbps"])
    df = df[["t_wall", "dt_s", "gpu", "link", "tx_gbps", "rx_gbps"]]
    df = df.sort_values(["t_wall", "gpu", "link"], kind="stable").reset_index(drop=True)

    info = {
        "n_samples": len(ts),
        "n_intervals": len(dt),
        "t_start": float(ts[0]),
        "t_end": float(ts[-1]),
        "dt_median": float(np.median(dt)),
        "dt_min": float(dt.min()),
        "dt_max": float(dt.max()),
        "active_links": {g: sorted(active[g]) for g in sorted(active)},
        "n_negative_diffs": n_neg,
        "n_missing_diffs": n_missing,
    }
    return df, info


def write_rates(df: pd.DataFrame, out_path: str | Path) -> None:
    out = df.copy()
    for c in ("t_wall", "dt_s", "tx_gbps", "rx_gbps"):
        out[c] = out[c].round(6)
    with gzip.open(out_path, "wt", compresslevel=6) as f:
        out.to_csv(f, index=False)


def load_rates(path: str | Path) -> pd.DataFrame:
    """Read back a rates csv.gz written by this module."""
    with gzip.open(path, "rt") as f:
        df = pd.read_csv(f)
    df["gpu"] = df["gpu"].astype("int16")
    df["link"] = df["link"].astype("int16")
    return df


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    ts, counts = parse_counter_log(argv[1])
    df, info = counters_to_rates(ts, counts)
    write_rates(df, argv[2])
    for k, v in info.items():
        print(f"{k}: {v}")
    print(f"rows: {len(df)}  -> {argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
