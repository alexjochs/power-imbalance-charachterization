"""Per-collective arrival skew across TP=8 ranks, from the CUPTI kernel log.

Usage: arrival_skew.py RUN --tag q90 [--recon DIR] [--dp 370] [--out DIR]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load(run: Path, tag: str) -> pd.DataFrame:
    p = next(run.glob(f"kernels_*_{tag}.csv.gz"))
    df = pd.read_csv(p, usecols=["start_ns", "dur_ns", "device", "name"],
                     dtype={"start_ns": np.int64, "dur_ns": np.int64,
                            "device": np.int16, "name": "category"})
    return df


def pct(x, q=(50, 90, 99)):
    return {f"p{k}": float(np.percentile(x, k)) for k in q} | {
        "mean": float(np.mean(x)), "max": float(np.max(x)), "n": int(len(x))}


def align_collectives(starts: dict, durs: dict, devs):
    ref = min(devs, key=lambda d: len(starts[d]))
    s_ref = starts[ref]
    gap = np.median(np.diff(s_ref)) if len(s_ref) > 1 else 1e9
    tol = 0.5 * gap
    S, D, ok = [], [], np.ones(len(s_ref), dtype=bool)
    for d in devs:
        sd, dd = starts[d], durs[d]
        j = np.clip(np.searchsorted(sd, s_ref), 1, len(sd) - 1)
        left, right = j - 1, j
        pick = np.where(np.abs(sd[left] - s_ref) <= np.abs(sd[right] - s_ref), left, right)
        ok &= np.abs(sd[pick] - s_ref) <= tol
        S.append(sd[pick]); D.append(dd[pick])
    S = np.stack(S)[:, ok]; D = np.stack(D)[:, ok]
    return S, D, float(ok.mean())


def union_busy(starts: np.ndarray, ends: np.ndarray, t0: int, t1: int,
               res_ns: int) -> np.ndarray:
    """Union coverage indicator on a res_ns grid via a difference array."""
    n = int((t1 - t0) // res_ns) + 2
    d = np.zeros(n + 1, dtype=np.int32)
    s = np.clip((starts - t0) // res_ns, 0, n - 1).astype(np.int64)
    e = np.clip((ends - t0 + res_ns - 1) // res_ns, 0, n).astype(np.int64)
    np.add.at(d, s, 1)
    np.add.at(d, e, -1)
    return (np.cumsum(d)[:n] > 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--tag", default="q90")
    ap.add_argument("--recon", default=None,
                    help="dir with reconstruction.npz (counter model, 1 kHz)")
    ap.add_argument("--dp", type=float, default=370.0,
                    help="compute-minus-spin swing in W for the two-state model")
    ap.add_argument("--res-us", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else HERE.parent / "results/power_analysis/arrival_skew" / f"{run.name}_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    df = load(run, args.tag)
    devs = sorted(df.device.unique())
    G = len(devs)
    is_nccl = df.name.astype(str).str.startswith("ncclDevKernel")
    is_ar = df.name.astype(str).str.contains("AllReduce")
    res: dict = {"run": str(run), "tag": args.tag, "devices": [int(d) for d in devs],
                 "rows": int(len(df))}

    ar = df[is_ar]
    starts = {d: np.sort(ar[ar.device == d].start_ns.values) for d in devs}
    durs = {d: ar[ar.device == d].sort_values("start_ns").dur_ns.values for d in devs}
    res["allreduce_count_per_device"] = {int(d): int(len(starts[d])) for d in devs}
    S, D, good = align_collectives(starts, durs, devs)
    arrive = (S.max(0) - S.min(0)) / 1e3
    leave = ((S + D).max(0) - (S + D).min(0)) / 1e3
    res["aligned_fraction"] = float(good)
    Sg, Dg = S, D
    early = (Sg.max(0)[None, :] - Sg) / 1e3        # us each rank waits for the last
    res["arrival_spread_us"] = pct(arrive)
    res["end_spread_us"] = pct(leave)
    res["allreduce_dur_us"] = pct(Dg.ravel() / 1e3)
    res["early_wait_us_per_gpu"] = {int(d): pct(early[i]) for i, d in enumerate(devs)}
    first = np.argmin(Sg, axis=0); last = np.argmax(Sg, axis=0)
    res["first_arrival_share"] = {int(d): float((first == i).mean()) for i, d in enumerate(devs)}
    res["last_arrival_share"] = {int(d): float((last == i).mean()) for i, d in enumerate(devs)}
    res["wait_fraction_of_allreduce_time"] = float(early.sum() / (Dg.sum() / 1e3))

    # ---- two-state phase model on a fine grid
    res_ns = int(args.res_us * 1e3)
    t0 = int(df.start_ns.min()); t1 = int((df.start_ns + df.dur_ns).max())
    comp = df[~is_nccl]
    busy = np.stack([union_busy(comp[comp.device == d].start_ns.values,
                                (comp[comp.device == d].start_ns + comp[comp.device == d].dur_ns).values,
                                t0, t1, res_ns) for d in devs]).astype(np.float32)  # (G, N)
    dev_k = busy - busy.mean(0, keepdims=True)
    edge = int(1e9 // res_ns)
    dev_k = dev_k[:, edge:-edge]; busy_w = busy[:, edge:-edge]
    res["compute_busy_fraction_per_gpu"] = {int(d): float(busy_w[i].mean()) for i, d in enumerate(devs)}
    res["disagree_fraction"] = float(((busy_w.max(0) - busy_w.min(0)) > 0).mean())
    pred = args.dp * dev_k
    res["two_state"] = {"dp_w": args.dp, "res_us": args.res_us,
                        "diff_rms_w_fine": float(np.sqrt((pred ** 2).mean())),
                        "diff_p99_w_fine": float(np.percentile(np.abs(pred), 99)),
                        "diff_max_w_fine": float(np.abs(pred).max())}
    # to 100 us and 1 ms
    for name, f in (("100us", int(100e3 // res_ns)), ("1ms", int(1e6 // res_ns))):
        m = (pred.shape[1] // f) * f
        p = pred[:, :m].reshape(G, -1, f).mean(2)
        res["two_state"][f"diff_rms_w_{name}"] = float(np.sqrt((p ** 2).mean()))
        res["two_state"][f"diff_p99_w_{name}"] = float(np.percentile(np.abs(p), 99))
        res["two_state"][f"diff_max_w_{name}"] = float(np.abs(p).max())

    # ---- compare with the counter reconstruction at 1 kHz, if present
    (out / "arrival_skew.json").write_text(json.dumps(res, indent=1))
    rec_dir = Path(args.recon) if args.recon else (HERE.parent / "results/power_analysis/dsv4pro_gpm_gpm" / args.tag
                                                   if run.name == "dsv4pro_gpm" else None)
    npz = rec_dir / "reconstruction.npz" if rec_dir else None
    if npz is not None and npz.exists():
        z = np.load(npz)
        t_r = z["t"]; P = z["power"].astype(np.float64)          # (n, 8)
        dt = float(np.median(np.diff(t_r)))
        f = int(round(dt * 1e9 / res_ns))
        m = (pred.shape[1] // f) * f
        pk = pred[:, :m].reshape(G, -1, f).mean(2)               # (G, nk) at dt
        meta = next(run.glob(f"kernels_*_{args.tag}.meta.json"))
        epoch = json.loads(meta.read_text())["TARGET_INFO_SESSION_START_TIME"][0]["utcEpochNs"] / 1e9
        tk = epoch + (t0 + edge * res_ns) / 1e9 + dt * np.arange(pk.shape[1])
        Pd = (P - P.mean(1, keepdims=True)).T
        bm = busy_w[:, :m].reshape(G, -1, f).mean(2).mean(0)
        pm = P.mean(1)
        best = None
        for lag_ms in range(-60, 61, 1):
            lag = lag_ms * 1e-3
            i = np.searchsorted(t_r, tk + lag)
            ok = (i > 0) & (i < len(t_r))
            if ok.sum() < 1000:
                continue
            r = np.corrcoef(bm[ok], pm[i[ok]])[0, 1]
            if best is None or r > best[1]:
                best = (lag_ms, r, i, ok)
        if best is None:
            raise SystemExit(f"no overlap: kernel span {tk[0]:.1f}-{tk[-1]:.1f}, recon {t_r[0]:.1f}-{t_r[-1]:.1f}")
        lag_ms, r_mean, i, ok = best
        rp = [float(np.corrcoef(pk[g][ok], Pd[g][i[ok]])[0, 1]) for g in range(G)]
        rms_c = float(np.sqrt((Pd[:, i[ok]] ** 2).mean()))
        rms_k = float(np.sqrt((pk[:, ok] ** 2).mean()))
        x = dev_k[:, :m].reshape(G, -1, f).mean(2)[:, ok].ravel()
        y = Pd[:, i[ok]].ravel()
        dp_fit = float((x * y).sum() / (x * x).sum())
        res["vs_counter_model"] = {
            "recon": str(npz), "grid_ms": dt * 1e3, "lag_ms_kernel_to_counter": lag_ms,
            "r_stack_mean": float(r_mean), "r_diff_per_gpu": rp,
            "r_diff_mean": float(np.mean(rp)),
            "counter_diff_rms_w": rms_c, "two_state_diff_rms_w": rms_k,
            "dp_w_least_squares": dp_fit,
            "r_diff_all": float(np.corrcoef(x, y)[0, 1]),
        }

    (out / "arrival_skew.json").write_text(json.dumps(res, indent=1))
    # figure
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        ax[0].hist(np.clip(arrive, 0, 3000), bins=120, color="0.3")
        ax[0].set_xlabel("arrival spread per all-reduce (us)"); ax[0].set_ylabel("count")
        ax[0].set_yscale("log")
        for gi, d in enumerate(devs):
            ax[1].hist(np.clip(early[gi], 0, 3000), bins=80, histtype="step", label=f"GPU {d}")
        ax[1].set_xlabel("early wait per rank (us)"); ax[1].set_yscale("log"); ax[1].legend(fontsize=6)
        if "vs_counter_model" in res:
            sl = slice(0, min(3000, ok.sum()))
            idx = np.where(ok)[0][sl]
            ax[2].plot(tk[idx] - tk[idx][0], Pd[0, i[idx]], lw=0.5, label="counter model, GPU 0")
            ax[2].plot(tk[idx] - tk[idx][0], pk[0, idx], lw=0.5, label=f"two-state x {args.dp:.0f} W, GPU 0")
            ax[2].set_xlabel("s"); ax[2].set_ylabel("differential (W)"); ax[2].legend(fontsize=7)
        fig.suptitle(f"{run.name} {args.tag}: arrival skew and phase differential")
        fig.tight_layout(); fig.savefig(out / "arrival_skew.png", dpi=130)
    except Exception as e:  # figure is optional
        res["figure_error"] = f"{type(e).__name__}: {e}"
    print(json.dumps({k: v for k, v in res.items() if k not in ("early_wait_us_per_gpu",)}, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
