"""Per-segment phase-skew analysis of a phase_cal run (scripts/phase_cal.py).

Usage: analyze_phase_cal.py RUN [--dp 370] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
from arrival_skew import align_collectives  # noqa: E402
RES_NS = 10_000
SETTLE_S = 3.0


def union_busy(starts, ends, t0, t1, res_ns):
    n = int((t1 - t0) // res_ns) + 2
    d = np.zeros(n + 1, dtype=np.int32)
    s = np.clip((starts - t0) // res_ns, 0, n - 1).astype(np.int64)
    e = np.clip((ends - t0 + res_ns - 1) // res_ns, 0, n).astype(np.int64)
    np.add.at(d, s, 1); np.add.at(d, e, -1)
    return (np.cumsum(d)[:n] > 0).astype(np.float32)


def pct(x):
    x = np.asarray(x)
    if len(x) == 0:
        return {}
    return {"p50": float(np.percentile(x, 50)), "p90": float(np.percentile(x, 90)),
            "p99": float(np.percentile(x, 99)), "mean": float(x.mean()), "n": int(len(x))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--dp", type=float, default=370.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else HERE.parent / "results/power_analysis/phase_cal" / run.name
    out.mkdir(parents=True, exist_ok=True)

    seg = json.load(open(run / "segments.json"))
    kmeta = json.load(open(next(run.glob("kernels_*.meta.json"))))
    epoch = kmeta["TARGET_INFO_SESSION_START_TIME"][0]["utcEpochNs"] / 1e9
    df = pd.read_csv(next(run.glob("kernels_*.csv.gz")),
                     usecols=["start_ns", "dur_ns", "device", "name"],
                     dtype={"start_ns": np.int64, "dur_ns": np.int64, "device": np.int16, "name": "category"})
    names = df.name.astype(str)
    is_nccl = (names.str.startswith("ncclDevKernel") | (names == "spin_kernel")).values
    is_ar = names.str.contains("AllReduce").values
    devs = sorted(df.device.unique()); G = len(devs)
    dev_uuid = {}
    for r in seg.get("ranks", []):
        dev_uuid[r["local_rank"]] = r["uuid"]
    p = pd.read_csv(run / "power.csv")
    norm = lambda u: str(u).replace("GPU-", "").lower()
    uuid_to_nvml = {norm(u): g for g, u in p.groupby("gpu").uuid.first().items()}
    dev_uuid = {k: norm(v) for k, v in dev_uuid.items()}

    res = {"run": str(run), "meta": {k: seg.get(k) for k in ("gemm_ms_rank0", "gemms_per_block", "sleep_cycles",
                                                             "skew_cycles_per_rank", "batches", "skew_us", "block_s", "sleep_s")},
           "segments": {}}
    for s in seg["segments"]:
        t0w, t1w = s["t_start"] + SETTLE_S, s["t_stop"] - 0.5
        if t1w <= t0w:
            continue
        r: dict = {"dur_s": round(s["t_stop"] - s["t_start"], 1)}
        # NVML by rank (via uuid)
        pw = p[(p.t_wall > t0w) & (p.t_wall < t1w)]
        by = {}
        for lr in range(G):
            u = dev_uuid.get(lr); g = uuid_to_nvml.get(u)
            w = pw[pw.gpu == g] if g is not None else pw.iloc[0:0]
            by[lr] = {"nvml_gpu": int(g) if g is not None else None,
                      "power_w": float(w.power_w_inst.mean()) if len(w) else None,
                      "sm_mhz": float(w.sm_mhz.mean()) if len(w) else None,
                      "temp_c": float(w.temp_c.mean()) if len(w) else None}
        pws = [v["power_w"] for v in by.values() if v["power_w"] is not None]
        r["nvml"] = by
        r["power_mean_w"] = float(np.mean(pws)); r["static_spread_w"] = float(np.max(pws) - np.min(pws))
        r["sm_mhz_min"] = float(min(v["sm_mhz"] for v in by.values() if v["sm_mhz"] is not None))
        # kernel window in session ns
        k0 = int((t0w - epoch) * 1e9); k1 = int((t1w - epoch) * 1e9)
        inwin = (df.start_ns.values >= k0) & (df.start_ns.values < k1)
        sub = df[inwin]; subn = is_nccl[inwin]; suba = is_ar[inwin]
        r["kernels_in_window"] = int(len(sub))
        if len(sub) < 100:
            res["segments"][s["name"]] = r; continue
        ar = sub[suba]
        cnt = ar.groupby("device").size()
        if len(cnt) == G and cnt.min() > 20:
            starts = {d: np.sort(ar[ar.device == d].start_ns.values) for d in devs}
            durs = {d: ar[ar.device == d].sort_values("start_ns").dur_ns.values for d in devs}
            S, D, okf = align_collectives(starts, durs, devs)
            arrive = (S.max(0) - S.min(0)) / 1e3
            early = (S.max(0)[None, :] - S) / 1e3
            r["allreduce"] = {"count_per_rank": {int(k): int(v) for k, v in cnt.items()},
                              "matched_fraction": okf,
                              "arrival_spread_us": pct(arrive),
                              "dur_us": pct(D.ravel() / 1e3),
                              "early_wait_us_mean_per_rank": {int(d): float(early[i].mean()) for i, d in enumerate(devs)},
                              "wait_fraction_of_allreduce_time": float(early.sum() / (D.sum() / 1e3))}
        # two-state differential
        comp = sub[~subn]
        busy = np.stack([union_busy(comp[comp.device == d].start_ns.values,
                                    (comp[comp.device == d].start_ns + comp[comp.device == d].dur_ns).values,
                                    k0, k1, RES_NS) for d in devs])
        dev = busy - busy.mean(0, keepdims=True)
        r["compute_busy_fraction"] = {int(d): float(busy[i].mean()) for i, d in enumerate(devs)}
        r["disagree_fraction"] = float(((busy.max(0) - busy.min(0)) > 0).mean())
        ts = {"dp_w": args.dp}
        for name, f in (("10us", 1), ("100us", 10), ("1ms", 100)):
            m = (dev.shape[1] // f) * f
            x = dev[:, :m].reshape(G, -1, f).mean(2) * args.dp
            ts[f"rms_w_{name}"] = float(np.sqrt((x ** 2).mean()))
            ts[f"p99_w_{name}"] = float(np.percentile(np.abs(x), 99))
            ts[f"max_w_{name}"] = float(np.abs(x).max())
        r["two_state"] = ts
        res["segments"][s["name"]] = r

    (out / "phase_cal.json").write_text(json.dumps(res, indent=1))
    # compact table
    rows = []
    for name, r in res["segments"].items():
        a = r.get("allreduce", {}).get("arrival_spread_us", {})
        t = r.get("two_state", {})
        rows.append({"segment": name, "P_mean_W": round(r.get("power_mean_w", 0), 0),
                     "static_spread_W": round(r.get("static_spread_w", 0), 1),
                     "sm_MHz_min": round(r.get("sm_mhz_min", 0), 0),
                     "arrive_p50_us": round(a.get("p50", float("nan")), 1), "arrive_p99_us": round(a.get("p99", float("nan")), 1),
                     "wait_frac": round(r.get("allreduce", {}).get("wait_fraction_of_allreduce_time", float("nan")), 3),
                     "disagree": round(r.get("disagree_fraction", float("nan")), 3),
                     "rms_10us": round(t.get("rms_w_10us", float("nan")), 1), "rms_100us": round(t.get("rms_w_100us", float("nan")), 1),
                     "rms_1ms": round(t.get("rms_w_1ms", float("nan")), 1), "p99_100us": round(t.get("p99_w_100us", float("nan")), 1)})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "phase_cal_table.csv", index=False)
    print(tab.to_string(index=False)); print("wrote", out)


if __name__ == "__main__":
    main()
