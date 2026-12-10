#!/usr/bin/env python3
"""Calibrate the nsys NVLink percent counters against measured link bytes."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

# "GPU 3: NVIDIA H200 NVL (UUID: GPU-5e5069b7-...)"
_GPU_RE = re.compile(r"^GPU (\d+): .*\(UUID: (GPU-[0-9a-fA-F-]+)\)")
# "\t Link 6: Data Tx: 21876340789 KiB"
_LINK_RE = re.compile(r"Link \d+: Data (Tx|Rx): (\d+) KiB")
_T_RE = re.compile(r"^T (\d+\.\d+)")

DIRS = ("tx", "rx")


def parse_counter_log(path: str | Path) -> tuple[np.ndarray, dict[tuple[str, str], np.ndarray]]:
    """Parse nvlink_counters.log -> (t_wall, {(uuid, 'tx'|'rx'): cumulative bytes})."""
    ts: list[float] = []
    snaps: list[dict] = []
    cur: dict = {}
    uuid = None
    t = None
    for ln in Path(path).read_text(errors="replace").splitlines():
        m = _T_RE.match(ln)
        if m:
            if cur and t is not None:
                ts.append(t)
                snaps.append(cur)
            cur, uuid, t = {}, None, float(m.group(1))
            continue
        m = _GPU_RE.match(ln)
        if m:
            uuid = m.group(2)
            for d in DIRS:
                cur.setdefault((uuid, d), 0.0)
            continue
        m = _LINK_RE.search(ln)
        if m and uuid is not None:
            k = (uuid, m.group(1).lower())
            cur[k] = cur.get(k, 0.0) + float(m.group(2)) * 1024.0
    if cur and t is not None:
        ts.append(t)
        snaps.append(cur)
    if not ts:
        return np.empty(0), {}
    keys = sorted({k for s in snaps for k in s})
    return np.array(ts), {k: np.array([s.get(k, np.nan) for s in snaps]) for k in keys}


def segment_gbps(t: np.ndarray, cum: dict, t0: float, t1: float,
                 guard_s: float = 2.0) -> dict[tuple[str, str], float]:
    """Mean GB/s (decimal) per (uuid, dir) over [t0, t1] from the counters."""
    i0 = int(np.searchsorted(t, t0 + guard_s))
    i1 = int(np.searchsorted(t, t1 - guard_s))
    if i1 <= i0 or i1 >= len(t):
        return {}
    dt = t[i1] - t[i0]
    return {k: float((c[i1] - c[i0]) / 1e9 / dt) for k, c in cum.items()}


def calibrate(run_dir: str | Path, pct_by_seg: dict[str, dict[tuple[str, str], float]],
              min_gbps: float = 1.0, min_pct: float = 1.5) -> dict:
    """Measure scale (GB/s per percent-point) per UUID and direction."""
    run = Path(run_dir)
    log = run / "nvlink_counters.log"
    if not log.exists():
        return {}
    t, cum = parse_counter_log(log)
    if not len(t):
        return {}
    segs = json.load(open(run / "segments.json"))["segments"]
    per_seg, samples = {}, {}
    for s in segs:
        gbps = segment_gbps(t, cum, s["t_start"], s["t_stop"])
        if not gbps:
            continue
        per_seg[s["name"]] = {f"{u}:{d}": g for (u, d), g in gbps.items()}
        pct = pct_by_seg.get(s["name"], {})
        for k, g in gbps.items():
            p = pct.get(k)
            if p is not None and g >= min_gbps and p >= min_pct:
                samples.setdefault(k, []).append(g / p)
    uuids = sorted({u for u, _ in cum})
    by_dir = {}
    for u in uuids:
        for d in DIRS:
            v = np.array(samples.get((u, d), []))
            by_dir[f"{u}:{d}"] = {"scale": float(v.mean()) if len(v) else None,
                                  "rel_spread": float(v.std() / v.mean()) if len(v) else None,
                                  "n": int(len(v))}
    scale, spread, n_samples, txrx = {}, {}, {}, {}
    for u in uuids:
        vals = [by_dir[f"{u}:{d}"]["scale"] for d in DIRS if by_dir[f"{u}:{d}"]["scale"]]
        allv = np.array(sum((samples.get((u, d), []) for d in DIRS), []))
        scale[u] = float(np.mean(vals)) if vals else 0.0
        spread[u] = float(allv.std() / allv.mean()) if len(allv) else 0.0
        n_samples[u] = int(len(allv))
        txrx[u] = float(abs(vals[0] - vals[1]) / np.mean(vals)) if len(vals) == 2 else None
    return {"scale_gbps_per_pct": scale, "rel_spread": spread, "n_samples": n_samples,
            "txrx_rel_diff": txrx, "by_direction": by_dir,
            "segment_gbps": per_seg, "counter": "user_data (requests+responses)",
            "source": str(log)}


def apply_scale(pct: np.ndarray, uuids: list[str], scale: dict[str, float]) -> np.ndarray:
    """Percent columns -> GB/s, column by column via UUID (NaN -> 0)."""
    out = np.nan_to_num(np.array(pct, dtype=float, copy=True))
    for j, u in enumerate(uuids):
        out[:, j] *= scale.get(u, 0.0)
    return out
