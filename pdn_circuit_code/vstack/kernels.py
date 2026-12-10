"""Per-kernel-launch traces -> fine-grained per-GPU activity signals."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

H200_MAX_THREADS = 132 * 2048  # sm_count * max threads per SM


def _label_key(labels) -> str:
    """Stable digest of a kernel-name list, for cache filenames."""
    h = hashlib.sha1("\x00".join(labels).encode()).hexdigest()
    return h[:12]


def session_epoch_s(meta_path: str | Path) -> float:
    meta = json.loads(Path(meta_path).read_text())
    return meta["TARGET_INFO_SESSION_START_TIME"][0]["utcEpochNs"] / 1e9


def load_kernels(path: str | Path):
    with gzip.open(path, "rt") as f:
        r = csv.reader(f)
        hdr = next(r)
        i_dev = hdr.index("device")
        i_start = hdr.index("start_ns")
        i_dur = hdr.index("dur_ns")
        i_name = hdr.index("name")
        i_dim = [hdr.index(c) for c in
                 ("grid_x", "grid_y", "grid_z", "block_x", "block_y", "block_z")]
        for row in r:
            threads = 1
            for i in i_dim:
                threads *= int(row[i])
            yield int(row[i_dev]), int(row[i_start]), int(row[i_dur]), threads, row[i_name]


def activity_bins(path: str | Path, bin_ms: float = 1.0,
                  max_threads: int = H200_MAX_THREADS,
                  weight_fn=None):
    """Occupancy-weighted busy time per (device, bin), streaming in two passes."""
    t0 = None
    t1 = None
    devs = set()
    for d, s, du, _, _ in load_kernels(path):
        devs.add(d)
        t0 = s if t0 is None else min(t0, s)
        e = s + du
        t1 = e if t1 is None else max(t1, e)
    devs = sorted(devs)
    dix = {d: i for i, d in enumerate(devs)}
    bin_ns = bin_ms * 1e6
    nb = int(np.ceil((t1 - t0) / bin_ns))
    act = np.zeros((nb, len(devs)))
    for d, s, du, threads, name in load_kernels(path):
        w = min(threads / max_threads, 1.0)
        if weight_fn is not None:
            w *= weight_fn(name, threads)
            if w == 0.0:
                continue
        b0 = int((s - t0) / bin_ns)
        b1 = int((s + du - t0) / bin_ns)
        if b0 == b1:
            act[b0, dix[d]] += du * w
        else:
            for b in range(b0, min(b1, nb - 1) + 1):
                lo = max(s, t0 + b * bin_ns)
                hi = min(s + du, t0 + (b + 1) * bin_ns)
                if hi > lo:
                    act[b, dix[d]] += (hi - lo) * w
    act /= bin_ns  # normalize to fraction of the bin
    t_s = (t0 + (np.arange(nb) + 0.5) * bin_ns) / 1e9
    return t_s, act, [str(d) for d in devs]


def kernel_class(name: str) -> str:
    """Coarse power-relevant kernel classes, by kernel name."""
    if name.startswith("ncclDevKernel"):
        return "nccl"
    n = name.lower()
    if "splitkreduce" in n or "reduce_kernel" in n:
        return "other"
    if "nvjet" in n or "gemm" in n or "cutlass" in n:
        return "gemm"
    if name == "device_kernel" or "fmha" in n or "flash" in n or "attn" in n or "mla" in n:
        return "attn"
    if n.startswith("triton_"):
        return "triton"
    return "other"


CLASS_NAMES = ["nccl", "gemm", "attn", "triton", "other"]


def class_activity_bins(path: str | Path, bin_ms: float = 50.0,
                        max_threads: int = H200_MAX_THREADS,
                        classify=kernel_class):
    """Occupancy-weighted busy time per (bin, device, class), streaming."""
    t0 = None
    t1 = None
    devs = set()
    for d, s, du, _, _ in load_kernels(path):
        devs.add(d)
        t0 = s if t0 is None else min(t0, s)
        e = s + du
        t1 = e if t1 is None else max(t1, e)
    devs = sorted(devs)
    dix = {d: i for i, d in enumerate(devs)}
    cix = {c: i for i, c in enumerate(CLASS_NAMES)}
    bin_ns = bin_ms * 1e6
    nb = int(np.ceil((t1 - t0) / bin_ns))
    act = np.zeros((nb, len(devs), len(CLASS_NAMES)))
    for d, s, du, threads, name in load_kernels(path):
        w = min(threads / max_threads, 1.0)
        c = cix[classify(name)]
        j = dix[d]
        b0 = int((s - t0) / bin_ns)
        b1 = int((s + du - t0) / bin_ns)
        if b0 == b1:
            act[b0, j, c] += du * w
        else:
            for b in range(b0, min(b1, nb - 1) + 1):
                lo = max(s, t0 + b * bin_ns)
                hi = min(s + du, t0 + (b + 1) * bin_ns)
                if hi > lo:
                    act[b, j, c] += (hi - lo) * w
    act /= bin_ns
    t_s = (t0 + (np.arange(nb) + 0.5) * bin_ns) / 1e9
    return t_s, act, [str(d) for d in devs], list(CLASS_NAMES)


def correlate_with_power(t_s, act, devs, power_trace, epoch_s: float,
                         agg_ms: float = 50.0, shift_s: float = 0.0):
    """Pearson r between kernel activity and NVML power per GPU at agg_ms bins."""
    t_wall = epoch_s + shift_s + t_s
    k = max(1, int(round(agg_ms / ((t_s[1] - t_s[0]) * 1e3))))
    n = (len(t_s) // k) * k
    act_c = act[:n].reshape(-1, k, act.shape[1]).mean(axis=1)
    t_c = t_wall[:n].reshape(-1, k).mean(axis=1)
    out = {}
    for j, d in enumerate(devs):
        if d not in power_trace.gpus:
            continue
        pj = power_trace.gpus.index(d)
        p = np.interp(t_c, power_trace.t, power_trace.power[:, pj])
        a = act_c[:, j]
        if a.std() > 0 and p.std() > 0:
            out[d] = float(np.corrcoef(a, p)[0, 1])
    return out


def kernel_activity_bins(path: str | Path, names: list[str], bin_ms: float = 50.0,
                         max_threads: int = H200_MAX_THREADS,
                         cache_dir: str | Path | None = None,
                         occupancy_weight: bool = True):
    """Occupancy-weighted busy time per (bin, device, kernel), streaming."""
    path = Path(path)
    labels = list(names) + ["rest"]
    if cache_dir is not None:
        basis = "occ" if occupancy_weight else "busy"
        key = (f"{path.stem}_{int(bin_ms)}ms_{basis}_"
               f"{_label_key(labels)}.npz")
        cache = Path(cache_dir) / key
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            return z["t_s"], z["act"], [str(d) for d in z["devs"]], labels
    else:
        cache = None

    t0 = t1 = None
    devs = set()
    for d, s, du, _, _ in load_kernels(path):
        devs.add(d)
        t0 = s if t0 is None else min(t0, s)
        e = s + du
        t1 = e if t1 is None else max(t1, e)
    devs = sorted(devs)
    dix = {d: i for i, d in enumerate(devs)}
    nix = {n: i for i, n in enumerate(names)}
    rest = len(names)
    bin_ns = bin_ms * 1e6
    nb = int(np.ceil((t1 - t0) / bin_ns))
    act = np.zeros((nb, len(devs), len(labels)))
    for d, s, du, threads, name in load_kernels(path):
        w = min(threads / max_threads, 1.0) if occupancy_weight else 1.0
        c = nix.get(name, rest)
        j = dix[d]
        b0 = int((s - t0) / bin_ns)
        b1 = int((s + du - t0) / bin_ns)
        if b0 == b1:
            act[b0, j, c] += du * w
        else:
            for b in range(b0, min(b1, nb - 1) + 1):
                lo = max(s, t0 + b * bin_ns)
                hi = min(s + du, t0 + (b + 1) * bin_ns)
                if hi > lo:
                    act[b, j, c] += (hi - lo) * w
    act /= bin_ns
    t_s = (t0 + (np.arange(nb) + 0.5) * bin_ns) / 1e9
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, t_s=t_s, act=act, devs=np.array(devs))
    return t_s, act, [str(d) for d in devs], labels


def kernel_dual_activity_bins(path: str | Path, names: list[str],
                              bin_ms: float = 50.0,
                              max_threads: int = H200_MAX_THREADS,
                              cache_dir: str | Path | None = None):
    """Both activity bases per (bin, device, kernel), in one pass over the log."""
    path = Path(path)
    labels = list(names) + ["rest"]
    cache = None
    if cache_dir is not None:
        key = (f"{path.stem}_{int(bin_ms)}ms_dual_"
               f"{_label_key(labels)}.npz")
        cache = Path(cache_dir) / key
        if cache.exists():
            z = np.load(cache, allow_pickle=True)
            return (z["t_s"], z["busy"], z["occ"],
                    [str(d) for d in z["devs"]], labels)

    t0 = t1 = None
    devs = set()
    for d, s, du, _, _ in load_kernels(path):
        devs.add(d)
        t0 = s if t0 is None else min(t0, s)
        e = s + du
        t1 = e if t1 is None else max(t1, e)
    devs = sorted(devs)
    dix = {d: i for i, d in enumerate(devs)}
    nix = {n: i for i, n in enumerate(names)}
    rest = len(names)
    bin_ns = bin_ms * 1e6
    nb = int(np.ceil((t1 - t0) / bin_ns))
    busy = np.zeros((nb, len(devs), len(labels)))
    occ = np.zeros((nb, len(devs), len(labels)))
    for d, s, du, threads, name in load_kernels(path):
        w = min(threads / max_threads, 1.0)
        c = nix.get(name, rest)
        j = dix[d]
        b0 = int((s - t0) / bin_ns)
        b1 = int((s + du - t0) / bin_ns)
        if b0 == b1:
            busy[b0, j, c] += du
            occ[b0, j, c] += du * w
        else:
            for b in range(b0, min(b1, nb - 1) + 1):
                lo = max(s, t0 + b * bin_ns)
                hi = min(s + du, t0 + (b + 1) * bin_ns)
                if hi > lo:
                    busy[b, j, c] += hi - lo
                    occ[b, j, c] += (hi - lo) * w
    busy /= bin_ns
    occ /= bin_ns
    t_s = (t0 + (np.arange(nb) + 0.5) * bin_ns) / 1e9
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, t_s=t_s, busy=busy, occ=occ,
                            devs=np.array(devs))
    return t_s, busy, occ, [str(d) for d in devs], labels


def top_kernels(path: str | Path, n: int = 12, max_threads: int = H200_MAX_THREADS,
                occupancy_weight: bool = True):
    """The n kernel names carrying the most activity, on the chosen basis."""
    import collections
    acc = collections.Counter()
    for _, _, du, threads, name in load_kernels(path):
        acc[name] += du * (min(threads / max_threads, 1.0)
                           if occupancy_weight else 1.0)
    total = sum(acc.values())
    return [(k, v / total) for k, v in acc.most_common(n)]


def nnls(A: np.ndarray, b: np.ndarray, max_iter: int = 500) -> np.ndarray:
    """Non-negative least squares (Lawson-Hanson active set)."""
    m, n = A.shape
    x = np.zeros(n)
    passive = np.zeros(n, dtype=bool)
    w = A.T @ (b - A @ x)
    for _ in range(max_iter):
        if passive.all() or (w[~passive] <= 1e-9).all():
            break
        cand = np.where(~passive, w, -np.inf)
        passive[int(np.argmax(cand))] = True
        for _ in range(max_iter):
            s = np.zeros(n)
            Ap = A[:, passive]
            s[passive], *_ = np.linalg.lstsq(Ap, b, rcond=None)
            if (s[passive] > 0).all():
                x = s
                break
            neg = passive & (s <= 0)
            alpha = np.min(x[neg] / (x[neg] - s[neg]))
            x = x + alpha * (s - x)
            passive &= x > 1e-11
        else:
            break
        w = A.T @ (b - A @ x)
    return x
