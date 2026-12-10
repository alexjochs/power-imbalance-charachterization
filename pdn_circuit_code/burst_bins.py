#!/usr/bin/env python3
"""Bin a burst run's single kernel log once, for every downstream question."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

H200_MAX_THREADS = 132 * 2048  # SMs * max resident threads per SM

COLS = ["start_ns", "dur_ns", "device", "grid_x", "grid_y", "grid_z",
        "block_x", "block_y", "block_z", "name"]
DTYPES = {c: np.int64 for c in COLS if c != "name"}


def _chunks(path, chunksize=4_000_000):
    with gzip.open(path, "rt") as f:
        for ch in pd.read_csv(f, usecols=COLS, dtype=DTYPES,
                              chunksize=chunksize):
            yield ch


def kernel_totals(path) -> pd.DataFrame:
    """Total busy seconds and occupancy-weighted seconds per kernel name."""
    busy, occ, n = {}, {}, {}
    for ch in _chunks(path):
        thr = (ch.grid_x * ch.grid_y * ch.grid_z
               * ch.block_x * ch.block_y * ch.block_z)
        w = np.minimum(thr / H200_MAX_THREADS, 1.0)
        d = ch.dur_ns.to_numpy(float)
        g = ch.groupby("name", sort=False)
        for k, v in g.dur_ns.sum().items():
            busy[k] = busy.get(k, 0.0) + float(v)
        ch = ch.assign(_o=d * w)
        for k, v in ch.groupby("name", sort=False)._o.sum().items():
            occ[k] = occ.get(k, 0.0) + float(v)
        for k, v in ch.groupby("name", sort=False).size().items():
            n[k] = n.get(k, 0) + int(v)
    df = pd.DataFrame({"busy_s": pd.Series(busy) / 1e9,
                       "occ_s": pd.Series(occ) / 1e9,
                       "launches": pd.Series(n)})
    return df.sort_values("busy_s", ascending=False)


def bin_log(path, names, bin_ms=50.0, n_gpu=8, t0_ns=0, t1_ns=None):
    """(t_s, busy, occ) with shape (n_bins, n_gpu, len(names)+1)."""
    labels = list(names) + ["rest"]
    nix = {k: i for i, k in enumerate(names)}
    rest = len(names)
    bin_ns = bin_ms * 1e6
    if t1_ns is None:
        t1_ns = 0
        for ch in _chunks(path):
            t1_ns = max(t1_ns, int((ch.start_ns + ch.dur_ns).max()))
    nb = int(np.ceil((t1_ns - t0_ns) / bin_ns))
    busy = np.zeros((nb, n_gpu, len(labels)))
    occ = np.zeros((nb, n_gpu, len(labels)))

    for ch in _chunks(path):
        thr = (ch.grid_x * ch.grid_y * ch.grid_z
               * ch.block_x * ch.block_y * ch.block_z).to_numpy(float)
        w = np.minimum(thr / H200_MAX_THREADS, 1.0)
        s = ch.start_ns.to_numpy(np.int64)
        du = ch.dur_ns.to_numpy(np.int64)
        dev = ch.device.to_numpy(np.int64)
        kid = ch.name.map(nix).fillna(rest).to_numpy(np.int64)
        b0 = ((s - t0_ns) / bin_ns).astype(np.int64)
        b1 = ((s + du - t0_ns) / bin_ns).astype(np.int64)
        ok = (b0 >= 0) & (b0 < nb)
        same = ok & (b0 == b1)
        flat = (b0[same] * n_gpu + dev[same]) * len(labels) + kid[same]
        np.add.at(busy.reshape(-1), flat, du[same].astype(float))
        np.add.at(occ.reshape(-1), flat, du[same] * w[same])
        for i in np.nonzero(ok & (b0 != b1))[0]:
            for b in range(b0[i], min(b1[i], nb - 1) + 1):
                lo = max(s[i], t0_ns + b * bin_ns)
                hi = min(s[i] + du[i], t0_ns + (b + 1) * bin_ns)
                if hi > lo:
                    busy[b, dev[i], kid[i]] += hi - lo
                    occ[b, dev[i], kid[i]] += (hi - lo) * w[i]
    busy /= bin_ns
    occ /= bin_ns
    t_s = (t0_ns + (np.arange(nb) + 0.5) * bin_ns) / 1e9
    return t_s, busy, occ, labels


def _merge(s: np.ndarray, e: np.ndarray):
    """Union of half-open intervals, vectorised. Returns merged (start, end)."""
    o = np.argsort(s, kind="stable")
    s, e = s[o], e[o]
    run_max = np.maximum.accumulate(e)
    new = np.empty(len(s), bool)
    new[0] = True
    new[1:] = s[1:] > run_max[:-1]
    gid = np.cumsum(new) - 1
    starts = s[new]
    ends = np.zeros(gid[-1] + 1, dtype=e.dtype)
    np.maximum.at(ends, gid, e)
    return starts, ends


def union_bins(path, bin_ms=50.0, n_gpu=8, t0_ns=0, t1_ns=None,
               exclude_prefix=None):
    """Fraction of each bin during which *at least one* kernel was resident."""
    dev, s, e = [], [], []
    for ch in _chunks(path):
        if exclude_prefix is not None:
            ch = ch[~ch.name.str.startswith(exclude_prefix)]
        dev.append(ch.device.to_numpy(np.int8))
        s.append(ch.start_ns.to_numpy(np.int64))
        e.append((ch.start_ns + ch.dur_ns).to_numpy(np.int64))
    dev = np.concatenate(dev)
    s = np.concatenate(s)
    e = np.concatenate(e)
    bin_ns = int(bin_ms * 1e6)
    if t1_ns is None:
        t1_ns = int(e.max())
    nb = int(np.ceil((t1_ns - t0_ns) / bin_ns))
    out = np.zeros((nb, n_gpu))
    for g in range(n_gpu):
        m = dev == g
        if not m.any():
            continue
        ms, me = _merge(s[m], e[m])
        b0 = (ms - t0_ns) // bin_ns
        b1 = (me - t0_ns) // bin_ns
        same = (b0 == b1) & (b0 >= 0) & (b0 < nb)
        np.add.at(out[:, g], b0[same], (me - ms)[same])
        for i in np.nonzero(~same)[0]:
            for b in range(max(int(b0[i]), 0), min(int(b1[i]), nb - 1) + 1):
                lo = max(int(ms[i]), t0_ns + b * bin_ns)
                hi = min(int(me[i]), t0_ns + (b + 1) * bin_ns)
                if hi > lo:
                    out[b, g] += hi - lo
    return out / bin_ns


def load_union(run_dir, cache_dir, bin_ms=50.0, n_gpu=8, nb=None,
               exclude_prefix=None):
    run_dir, cache_dir = Path(run_dir), Path(cache_dir)
    src = sorted(run_dir.glob("kernels_*_all.csv.gz"))[0]
    suf = "all" if exclude_prefix is None else f"ex_{exclude_prefix[:12]}"
    key = cache_dir / f"{src.name[:-7]}_{int(bin_ms)}ms_union_{suf}.npy"
    if key.exists():
        u = np.load(key)
    else:
        u = union_bins(src, bin_ms=bin_ms, n_gpu=n_gpu,
                       exclude_prefix=exclude_prefix)
        np.save(key, u)
    if nb is not None and len(u) < nb:
        u = np.vstack([u, np.zeros((nb - len(u), u.shape[1]))])
    return u[:nb] if nb else u


def load_or_build(run_dir, cache_dir, top=24, bin_ms=50.0, extra_names=()):
    """Cached (t_s, busy, occ, labels, epoch_s, totals)."""
    run_dir, cache_dir = Path(run_dir), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    src = sorted(run_dir.glob("kernels_*_all.csv.gz"))[0]
    meta = json.loads(str(src).replace(".csv.gz", ".meta.json")
                      and Path(str(src).replace(".csv.gz", ".meta.json")).read_text())
    epoch = meta["TARGET_INFO_SESSION_START_TIME"][0]["utcEpochNs"] / 1e9

    tot_path = cache_dir / f"{src.name[:-7]}_totals.csv"
    if tot_path.exists():
        totals = pd.read_csv(tot_path, index_col=0)
    else:
        totals = kernel_totals(src)
        totals.to_csv(tot_path)

    names = list(totals.index[:top])
    for k in extra_names:
        if k not in names:
            names.append(k)
    key = cache_dir / f"{src.name[:-7]}_{int(bin_ms)}ms_{len(names)}k.npz"
    if key.exists():
        z = np.load(key, allow_pickle=True)
        return (z["t_s"], z["busy"], z["occ"], [str(x) for x in z["labels"]],
                epoch, totals)
    t_s, busy, occ, labels = bin_log(src, names, bin_ms=bin_ms)
    np.savez_compressed(key, t_s=t_s, busy=busy, occ=occ,
                        labels=np.array(labels, dtype=object))
    return t_s, busy, occ, labels, epoch, totals


if __name__ == "__main__":
    import sys
    t_s, busy, occ, labels, epoch, totals = load_or_build(
        sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "../artifacts/cache")
    print(totals.head(30).to_string())
    print(busy.shape, t_s[0], t_s[-1], epoch)
