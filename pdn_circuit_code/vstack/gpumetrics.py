"""Load nsys GPU-metrics samples (extract_gpu_metrics.py output) onto wall time."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

HBM_PEAK_BPS = 4.814e12
PCIE5_X16_PEAK_BPS = 64e9

# activity columns worth carrying, in the wide csv's naming
ACTIVITY_COLS = [
    "gpc_clock_frequency", "sms_active", "sm_issue", "tensor_active",
    "compute_warps_in_flight", "unallocated_warps_in_active_sms",
    "dram_read_bandwidth", "dram_write_bandwidth",
    "nvlink_rx_requests_user_data", "nvlink_rx_responses_user_data",
    "nvlink_tx_requests_user_data", "nvlink_tx_responses_user_data",
    "nvlink_rx_requests_protocol_data", "nvlink_rx_responses_protocol_data",
    "nvlink_tx_requests_protocol_data", "nvlink_tx_responses_protocol_data",
    "pcie_rx_throughput", "pcie_tx_throughput",
]


def session_epoch(meta_path: str | Path) -> tuple[float, int]:
    """(utc epoch seconds of session start, system-clock ns at that instant)."""
    m = json.load(open(meta_path))
    s = m["TARGET_INFO_SESSION_START_TIME"][0]
    return s["utcEpochNs"] / 1e9, int(s["systemClockNs"])


def _col_name(s: str) -> str:
    import re
    s = re.sub(r"\[.*?\]", "", s)
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return s.lower()


def per_device_columns(meta: dict) -> dict[int, dict[str, int]]:
    """gpu index -> {metric name: csv column position} from the sidecar."""
    if meta.get("columns_keyed_by_name"):        # fixed extractor: explicit map
        return {int(g): dict(v) for g, v in meta["columns_by_gpu"].items()}
    order = {m: 2 + i for i, m in enumerate(meta["metric_ids"])}
    out: dict[int, dict[str, int]] = {}
    for r in meta.get("metric_info", []):
        g = int(r["typeId"]) & 0xFF
        name = _col_name(r["metricName"])
        d = out.setdefault(g, {})
        if name not in d and r["metricId"] in order:
            d[name] = order[r["metricId"]]
    return out


def device_uuids(meta_path: str | Path) -> dict[int, str]:
    """nsys device index -> NVML-style 'GPU-<uuid>' from the sidecar."""
    m = json.load(open(meta_path))
    out = {}
    for r in m.get("TARGET_INFO_GPU", []):
        out[int(r["id"])] = "GPU-" + r["uuid"]
    return out


@dataclass
class GpuMetrics:
    """One window's samples pivoted to (T, N) arrays per metric."""

    t: np.ndarray                      # (T,) unix seconds
    metrics: dict[str, np.ndarray]     # name -> (T, N) percent (clock: MHz)
    gpus: list[int]                    # nsys device index, column order
    uuids: list[str]                   # NVML UUID per column
    fs: float                          # nominal sample rate, Hz
    source: str = ""
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, csv_path: str | Path, meta_path: str | Path | None = None,
             cols: list[str] | None = None) -> "GpuMetrics":
        csv_path = Path(csv_path)
        meta_path = Path(meta_path) if meta_path else csv_path.with_suffix("").with_suffix(".meta.json")
        meta = json.load(open(meta_path))
        epoch, sys_ns = session_epoch(meta_path)
        cols = cols or ACTIVITY_COLS
        colmap = per_device_columns(meta)          # gpu -> {name: csv position}
        wanted = [c for c in cols if any(c in m for m in colmap.values())]
        pos = sorted({m[c] for m in colmap.values() for c in wanted if c in m})
        ncol = 2 + len(meta["metric_columns"])
        df = pd.read_csv(csv_path, header=0, names=[f"c{i}" for i in range(ncol)],
                         usecols=[0, 1] + pos)
        df = df.rename(columns={"c0": "t_ns", "c1": "gpu"})
        gpus = sorted(df.gpu.unique().tolist())
        dt = np.median(np.diff(df.t_ns[df.gpu == gpus[0]].to_numpy()))
        fs = float(f"{1e9 / dt:.3g}")           # nominal rate (10 kHz, 1 kHz, ...)
        period_ns = int(round(1e9 / fs))
        base_ns = int(df.t_ns.min())
        if base_ns > sys_ns // 2:          # absolute system-clock stamps
            base_ns -= sys_ns
        df["k"] = ((df.t_ns - df.t_ns.min()) // period_ns).astype(np.int64)
        df = df.drop_duplicates(["gpu", "k"])
        span = df.groupby("gpu").k.agg(["min", "max"])
        k = np.arange(span["min"].max(), span["max"].min() + 1)
        df = df[(df.k >= k[0]) & (df.k <= k[-1])]
        t = epoch + base_ns / 1e9 + k * (period_ns / 1e9)
        metrics = {}
        for c in wanted:
            w = np.full((len(k), len(gpus)), np.nan)
            for j, g in enumerate(gpus):
                p = colmap.get(g, {}).get(c)
                if p is None:
                    continue
                d = df[df.gpu == g].set_index("k")[f"c{p}"].reindex(k)
                w[:, j] = d.to_numpy(float)
            metrics[c] = w
        uu = device_uuids(meta_path)
        return cls(t=t, metrics=metrics, gpus=gpus,
                   uuids=[uu.get(g, "") for g in gpus], fs=fs,
                   source=str(csv_path), meta={"epoch": epoch, "sys_ns": sys_ns,
                                               "columns_by_gpu": colmap})

    def window(self, t0: float, t1: float) -> "GpuMetrics":
        m = (self.t >= t0) & (self.t < t1)
        return GpuMetrics(t=self.t[m], metrics={k: v[m] for k, v in self.metrics.items()},
                          gpus=self.gpus, uuids=self.uuids, fs=self.fs,
                          source=self.source, meta=self.meta)

    def bin(self, bin_s: float) -> "GpuMetrics":
        k = np.floor((self.t - self.t[0]) / bin_s).astype(np.int64)
        nb = int(k.max()) + 1
        t = self.t[0] + (np.arange(nb) + 0.5) * bin_s
        cnt = np.bincount(k, minlength=nb).astype(float)
        out = {}
        for name, v in self.metrics.items():
            acc = np.zeros((nb, v.shape[1]))
            for j in range(v.shape[1]):
                acc[:, j] = np.bincount(k, weights=np.nan_to_num(v[:, j]), minlength=nb)
            out[name] = acc / np.maximum(cnt, 1)[:, None]
        return GpuMetrics(t=t, metrics=out, gpus=self.gpus, uuids=self.uuids,
                          fs=1.0 / bin_s, source=self.source, meta=self.meta)

    def nvlink_total(self, kind: str = "user") -> np.ndarray:
        """Summed NVLink percent (RX+TX, requests+responses) per GPU."""
        names = [f"nvlink_{d}_{r}_{kind}_data" for d in ("rx", "tx")
                 for r in ("requests", "responses")]
        return sum(np.nan_to_num(self.metrics[n]) for n in names if n in self.metrics)

    def align_to(self, t_target: np.ndarray, bin_s: float) -> dict[str, np.ndarray]:
        out = {}
        edges = np.concatenate([t_target - bin_s / 2, [t_target[-1] + bin_s / 2]])
        idx = np.searchsorted(edges, self.t, side="right") - 1
        ok = (idx >= 0) & (idx < len(t_target))
        cnt = np.bincount(idx[ok], minlength=len(t_target)).astype(float)
        for name, v in self.metrics.items():
            acc = np.zeros((len(t_target), v.shape[1]))
            for j in range(v.shape[1]):
                acc[:, j] = np.bincount(idx[ok], weights=np.nan_to_num(v[ok, j]),
                                        minlength=len(t_target))
            acc /= np.maximum(cnt, 1)[:, None]
            acc[cnt == 0] = np.nan
            out[name] = acc
        return out
