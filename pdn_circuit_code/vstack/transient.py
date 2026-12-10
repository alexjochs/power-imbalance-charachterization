"""Differential (imbalance) excitation and per-node transient response of the stack."""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

V_DOMAIN = 0.85
N_STACK = 8
NVML_LAG_S = 0.10

LOG_COLS = ["start_ns", "dur_ns", "device", "name"]
LOG_DTYPES = {"start_ns": np.int64, "dur_ns": np.int64, "device": np.int64}


def _key(*parts) -> str:
    return hashlib.sha1("\x00".join(str(p) for p in parts).encode()).hexdigest()[:12]


def _chunks(path, chunksize=4_000_000, keep=None):
    with gzip.open(path, "rt") as f:
        for ch in pd.read_csv(f, usecols=LOG_COLS, dtype=LOG_DTYPES,
                              chunksize=chunksize):
            if keep is not None:
                ch = ch[ch.name.isin(keep)]
            if len(ch):
                yield ch


def bin_kernel_power(path, prices: dict[str, float], bin_ms: float,
                     n_gpu: int = N_STACK, groups: dict[str, int] | None = None,
                     n_groups: int | None = None, cache_dir=None,
                     t1_ns: int | None = None):
    """Priced per-GPU power on a fixed grid, one vectorised pass over the log."""
    path = Path(path)
    prices = {k: float(v) for k, v in prices.items() if v != 0.0}
    groups = groups or {k: 0 for k in prices}
    n_groups = n_groups if n_groups is not None else (max(groups.values()) + 1)

    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / (
            f"{path.stem}_{bin_ms:g}ms_{n_groups}g_"
            f"{_key(sorted(prices.items()), sorted(groups.items()), t1_ns)}.npz")
        if cache.exists():
            z = np.load(cache)
            return z["t_s"], z["arr"]

    keep = set(prices)
    bin_ns = int(round(bin_ms * 1e6))
    if t1_ns is None:
        t1_ns = 0
        for ch in _chunks(path, keep=keep):
            t1_ns = max(t1_ns, int((ch.start_ns + ch.dur_ns).max()))
    nb = int(np.ceil(t1_ns / bin_ns)) + 1
    arr = np.zeros((nb, n_gpu, n_groups))
    diff = np.zeros((nb + 1, n_gpu, n_groups))   # difference array for whole bins

    pvec = {k: prices[k] for k in keep}
    for ch in _chunks(path, keep=keep):
        s = np.clip(ch.start_ns.to_numpy(np.int64), 0, t1_ns)
        e = np.clip(s + ch.dur_ns.to_numpy(np.int64), 0, t1_ns)
        dev = ch.device.to_numpy(np.int64)
        w = ch.name.map(pvec).to_numpy(float)
        g = ch.name.map(groups).to_numpy(np.int64)
        ok = (e > s) & (dev >= 0) & (dev < n_gpu)
        s, e, dev, w, g = s[ok], e[ok], dev[ok], w[ok], g[ok]
        b0 = s // bin_ns
        b1 = (e - 1) // bin_ns
        flat = (dev * n_groups + g)

        same = b0 == b1
        if same.any():
            np.add.at(arr.reshape(nb, -1),
                      (b0[same], flat[same]), (e - s)[same] * w[same])
        st = ~same
        if st.any():
            b0s, b1s, ss, es = b0[st], b1[st], s[st], e[st]
            ws, fs = w[st], flat[st]
            head = (b0s + 1) * bin_ns - ss
            tail = es - b1s * bin_ns
            np.add.at(arr.reshape(nb, -1), (b0s, fs), head * ws)
            np.add.at(arr.reshape(nb, -1), (b1s, fs), tail * ws)
            interior = b1s > b0s + 1
            if interior.any():
                np.add.at(diff.reshape(nb + 1, -1),
                          (b0s[interior] + 1, fs[interior]),
                          bin_ns * ws[interior])
                np.add.at(diff.reshape(nb + 1, -1),
                          (b1s[interior], fs[interior]),
                          -bin_ns * ws[interior])

    arr += np.cumsum(diff[:nb], axis=0)
    arr /= bin_ns                      # busy nanoseconds -> busy fraction * price
    t_s = (np.arange(nb) + 0.5) * bin_ns / 1e9
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, t_s=t_s, arr=arr)
    return t_s, arr


def load_prices(fit_json, variant="anchored busy-basis, free intercept"):
    """(prices, idle_w, meta) from a fit_kernel_weights.py output."""
    d = json.loads(Path(fit_json).read_text())
    v = d["variants"][variant]
    prices = {k: float(w) for k, w in v["weights_w"].items()
              if w != 0.0 and k != "rest"}
    return prices, [float(x) for x in v["idle_w"]], {
        "fit": str(fit_json), "variant": variant, "basis": v["basis"],
        "fit_windows": d.get("fit_windows"), "anchors": v.get("anchored"),
    }


def reconstruct(run_dir, tag, prices, idle_w, bin_ms, cache_dir=None,
                groups=None, n_groups=None, n_gpu=N_STACK):
    """Per-GPU reconstructed power on a fine grid, on the power trace's wall clock."""
    import glob
    csv_path = glob.glob(f"{run_dir}/kernels_*_{tag}.csv.gz")[0]
    meta = json.loads(Path(csv_path.replace(".csv.gz", ".meta.json")).read_text())
    epoch = meta["TARGET_INFO_SESSION_START_TIME"][0]["utcEpochNs"] / 1e9
    t_s, chan = bin_kernel_power(csv_path, prices, bin_ms, n_gpu=n_gpu,
                                 groups=groups, n_groups=n_groups,
                                 cache_dir=cache_dir)
    power = chan.sum(axis=2) + np.asarray(idle_w, float)[None, :n_gpu]
    return {"tag": tag, "t_wall": epoch + NVML_LAG_S + t_s, "t_s": t_s,
            "power": power, "chan": chan, "epoch": epoch, "source": csv_path,
            "bin_ms": bin_ms}


def differential(power: np.ndarray):
    """(dev, common) from a (T, N) per-GPU power array, in watts."""
    common = power.mean(axis=1)
    return power - common[:, None], common


def to_current(watts, v_domain: float = V_DOMAIN):
    """Watts of differential -> amps at the nominal domain voltage."""
    return np.asarray(watts, float) / v_domain


def welch(x, fs, nperseg=None, detrend=True):
    """Hann Welch PSD, 50 % overlap (no scipy in this venv). One-sided, W^2/Hz."""
    x = np.asarray(x, float)
    if nperseg is None:
        nperseg = min(1024, 2 * (len(x) // 8))
    nperseg = max(16, int(nperseg) // 2 * 2)
    if len(x) < nperseg:
        nperseg = max(16, len(x) // 2 * 2)
    win = np.hanning(nperseg)
    scale = fs * (win ** 2).sum()
    step = nperseg // 2
    segs = []
    for a in range(0, len(x) - nperseg + 1, step):
        seg = x[a:a + nperseg]
        if detrend:
            seg = seg - seg.mean()
        segs.append(np.abs(np.fft.rfft(seg * win)) ** 2 / scale)
    if not segs:
        return np.array([]), np.array([])
    psd = np.mean(segs, axis=0)
    psd[1:-1] *= 2
    return np.fft.rfftfreq(nperseg, 1 / fs), psd


def differential_spectrum(dev: np.ndarray, fs: float, nperseg=None):
    """PSD of the differential, averaged over the eight domains."""
    ps, f = [], None
    for g in range(dev.shape[1]):
        f, p = welch(dev[:, g], fs, nperseg)
        ps.append(p)
    return f, np.mean(ps, axis=0)


def cumulative_fraction(f, psd):
    """Fraction of the AC differential variance carried below each frequency."""
    if len(f) < 2:
        return np.array([]), np.array([])
    c = np.cumsum(psd) * (f[1] - f[0])
    return f, c / c[-1] if c[-1] > 0 else c


def band_frequency(f, psd, q):
    """Frequency below which fraction q of the AC differential variance sits."""
    f, c = cumulative_fraction(f, psd)
    return float(np.interp(q, c, f)) if len(f) else float("nan")


@dataclass(frozen=True)
class NodeParams:
    """One stack node's mitigation hardware."""
    f_bw_hz: float
    p_rated_w: float
    c_node_f: float
    v_domain: float = V_DOMAIN
    esr_ohm: float = 0.0

    @property
    def i_rated_a(self) -> float:
        return self.p_rated_w / self.v_domain

    @property
    def z_plateau_ohm(self) -> float:
        """|Z| below the balancer bandwidth: 1 / (2*pi*f_bw*C)."""
        return 1.0 / (2 * np.pi * self.f_bw_hz * self.c_node_f)


def node_impedance(f, p: NodeParams):
    """|Z(f)| of one node, ohms: 1 / |C * (j*2*pi*f + 2*pi*f_bw)| (+ ESR)."""
    f = np.asarray(f, float)
    w = 2j * np.pi * f + 2 * np.pi * p.f_bw_hz
    return np.abs(1.0 / (p.c_node_f * w)) + p.esr_ohm


def node_response(di: np.ndarray, dt: float, params) -> dict:
    """Node voltage excursion for a differential-current excitation."""
    single = isinstance(params, NodeParams)
    plist = [params] if single else list(params)
    P, N = len(plist), di.shape[1]
    w = np.array([2 * np.pi * q.f_bw_hz for q in plist])[:, None]
    C = np.array([q.c_node_f for q in plist])[:, None]
    esr = np.array([q.esr_ohm for q in plist])[:, None]
    ilim = np.array([q.i_rated_a for q in plist])[:, None]

    a = np.exp(-w * dt)                 # balancer state decay over one step
    b = (1.0 - a) / (w * C)             # charge delivered to C over one step

    v = np.zeros((P, N))
    ibal = np.zeros((P, N))
    vmax = np.zeros((P, N))
    vsum = np.zeros((P, N))
    vsq = np.zeros((P, N))
    ipk = np.zeros((P, N))
    nclip = np.zeros((P, N))
    for t in range(di.shape[0]):
        d = di[t][None, :]
        resid = d - ibal
        v = v + resid * b               # capacitor integral, exact for ZOH
        vn = np.abs(v + esr * resid)    # node excursion incl. optional ESR step
        vmax = np.maximum(vmax, vn)
        vsum += v
        vsq += v * v
        ibal = d + (ibal - d) * a       # first-order tracking of the command
        over = np.abs(ibal) > ilim
        if over.any():
            ibal = np.clip(ibal, -ilim, ilim)
            nclip += over
        ipk = np.maximum(ipk, np.abs(ibal))
    T = di.shape[0]
    mean = vsum / T
    return {
        "v_max": vmax,
        "v_rms": np.sqrt(np.maximum(vsq / T - mean ** 2, 0.0)),
        "v_mean": mean,
        "i_bal_peak": ipk,
        "clip_fraction": nclip / T,
    }


def node_response_linear(di: np.ndarray, dt: float, p: NodeParams):
    """Unclipped node response by FFT, for cross-checking node_response."""
    T = di.shape[0]
    f = np.fft.rfftfreq(T, dt)
    H = 1.0 / (p.c_node_f * (2j * np.pi * f + 2 * np.pi * p.f_bw_hz))
    return np.fft.irfft(np.fft.rfft(di, axis=0) * H[:, None], n=T, axis=0)


def charge_deficit(di, dt, f_bw_grid, p_rated_w=1e9, v_domain=V_DOMAIN):
    """Peak charge the node capacitance has to hold, versus balancer bandwidth."""
    grid = [NodeParams(fb, p_rated_w, 1.0, v_domain) for fb in f_bw_grid]
    r = node_response(di, dt, grid)
    return r["v_max"].max(axis=1), r["clip_fraction"].max(axis=1)


def sizing_map(di, dt, f_bw_grid, c_grid, p_rated_w, v_domain=V_DOMAIN):
    """max |dV| over the record for every (f_bw, C) at one balancer rating."""
    q, clip = charge_deficit(di, dt, f_bw_grid, p_rated_w, v_domain)
    c = np.asarray(c_grid, float)
    return {
        "v_max": q[:, None] / c[None, :],
        "clip_fraction": np.repeat(clip[:, None], len(c), axis=1),
        "q_coulomb": q,
    }


def excursion_durations(x: np.ndarray, dt: float, threshold: float):
    """Durations (s) of the runs where |x| stays above `threshold`."""
    m = np.abs(np.asarray(x)) > threshold
    if m.ndim > 1:
        m = m.any(axis=1)
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return (ends - starts) * dt
