"""Load and window the 20 Hz NVML power traces produced by traced_serve.sh."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class PowerTrace:
    """Per-GPU power time series pivoted to aligned arrays."""

    t: np.ndarray            # (T,) unix seconds, sampler loop timestamps
    power: np.ndarray        # (T, N) watts per GPU
    gpus: list[str]
    windows: dict[str, tuple[float, float]] = field(default_factory=dict)
    source: str = ""
    temp: np.ndarray | None = None   # (T, N) die temperature in C, if requested

    @classmethod
    def load(cls, run_dir: str | Path, prefer_instant: bool = True,
             with_temp: bool = False) -> "PowerTrace":
        """Load the run's power trace."""
        run_dir = Path(run_dir)
        df = pd.read_csv(run_dir / "power.csv")
        col = "power_w"
        if prefer_instant and df["power_w_inst"].notna().mean() > 0.99:
            col = "power_w_inst"
        df = df.dropna(subset=[col])
        wide = df.pivot_table(index="t_wall", columns="gpu", values=col)
        wide = wide.dropna()

        temp = None
        if with_temp and "temp_c" in df.columns:
            tw = df.pivot_table(index="t_wall", columns="gpu", values="temp_c")
            tw = tw.reindex(wide.index)
            if tw.notna().all().all():
                temp = tw.to_numpy(float)

        windows = {}
        for f in run_dir.glob("capture_wall_*_start.txt"):
            tag = f.name[len("capture_wall_"):-len("_start.txt")]
            stop = run_dir / f"capture_wall_{tag}_stop.txt"
            if stop.exists():
                windows[tag] = (float(f.read_text()), float(stop.read_text()))

        return cls(
            t=wide.index.to_numpy(float),
            power=wide.to_numpy(float),
            gpus=[str(g) for g in wide.columns],
            windows=windows,
            source=str(run_dir),
            temp=temp,
        )

    # ---- slicing ----

    def window(self, tag: str) -> "PowerTrace":
        t0, t1 = self.windows[tag]
        return self.between(t0, t1)

    def between(self, t0: float, t1: float) -> "PowerTrace":
        m = (self.t >= t0) & (self.t <= t1)
        return PowerTrace(self.t[m], self.power[m], self.gpus, self.windows,
                          self.source,
                          None if self.temp is None else self.temp[m])

    # ---- imbalance metrics ----

    def stack_mean(self) -> np.ndarray:
        return self.power.mean(axis=1)

    def deviation(self) -> np.ndarray:
        """(T, N) per-GPU deviation from the stack mean at each sample."""
        return self.power - self.stack_mean()[:, None]

    def spread(self) -> np.ndarray:
        """(T,) max-min power across GPUs at each sample."""
        return self.power.max(axis=1) - self.power.min(axis=1)

    def summary(self) -> dict:
        dev = self.deviation()
        mean = self.stack_mean()
        spread = self.spread()
        with np.errstate(invalid="ignore"):
            spread_pct = 100.0 * spread / mean
        return {
            "n_samples": int(len(self.t)),
            "duration_s": float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0,
            "per_gpu_mean_w": {g: float(m) for g, m in zip(self.gpus, self.power.mean(axis=0))},
            "stack_mean_w": float(mean.mean()),
            "stack_total_w": float(self.power.sum(axis=1).mean()),
            "spread_w": _dist_stats(spread),
            "spread_pct_of_mean": _dist_stats(spread_pct),
            "abs_deviation_w": _dist_stats(np.abs(dev).ravel()),
            "worst_abs_deviation_w": float(np.abs(dev).max()) if dev.size else 0.0,
        }

    def summarize_windows(self) -> dict:
        out = {"full_run": self.summary()}
        for tag in sorted(self.windows):
            w = self.window(tag)
            if len(w.t):
                out[tag] = w.summary()
        return out


def _dist_stats(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    q = np.percentile(x, [50, 95, 99])
    return {
        "mean": float(x.mean()),
        "p50": float(q[0]),
        "p95": float(q[1]),
        "p99": float(q[2]),
        "max": float(x.max()),
    }


def write_summary(trace: PowerTrace, out_path: str | Path) -> dict:
    s = trace.summarize_windows()
    Path(out_path).write_text(json.dumps(s, indent=1))
    return s
