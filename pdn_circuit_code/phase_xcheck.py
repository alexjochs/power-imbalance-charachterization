"""Is the 10 kHz counter differential phase skew, or sample-phase aliasing?

Usage: phase_xcheck.py RUN --tag q90 [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES_NS = 10_000          # kernel reference grid
PER_NS = 100_000         # counter period
W = PER_NS // RES_NS


def union_busy(starts, ends, t0, t1, res_ns):
    n = int((t1 - t0) // res_ns) + 2
    d = np.zeros(n + 1, dtype=np.int32)
    s = np.clip((starts - t0) // res_ns, 0, n - 1).astype(np.int64)
    e = np.clip((ends - t0 + res_ns - 1) // res_ns, 0, n).astype(np.int64)
    np.add.at(d, s, 1); np.add.at(d, e, -1)
    return (np.cumsum(d)[:n] > 0).astype(np.float32)


def window_mean(cs: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Mean over the W cells ending at index j (exclusive), from a cumsum."""
    j = np.clip(j, W, len(cs) - 1)
    return (cs[j] - cs[j - W]) / W


def r(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--tag", default="q90")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lag-us", type=int, default=1500)
    ap.add_argument("--segments", default=None, help="segments.json: also report per segment")
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else HERE.parent / "results/power_analysis/phase_xcheck" / f"{run.name}_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    kp = next(run.glob(f"kernels_*_{args.tag}.csv.gz"))
    df = pd.read_csv(kp, usecols=["start_ns", "dur_ns", "device", "name"],
                     dtype={"start_ns": np.int64, "dur_ns": np.int64, "device": np.int16, "name": "category"})
    nm = df.name.astype(str)
    nccl = (nm.str.startswith("ncclDevKernel") | (nm == "spin_kernel")).values   # spin_kernel = torch.cuda._sleep
    devs = sorted(df.device.unique()); G = len(devs)

    gp = next(run.glob(f"gpumetrics_*_{args.tag}.csv.gz"))
    gm = pd.read_csv(gp, usecols=["t_ns", "gpu", "sms_active", "tensor_active"])
    gm = gm.sort_values(["gpu", "t_ns"])
    T = {g: gm[gm.gpu == g].t_ns.values for g in devs}
    C = {g: {c: np.nan_to_num(gm[gm.gpu == g][c].values.astype(np.float32)) for c in ("sms_active", "tensor_active")} for g in devs}
    phase = {int(g): int(T[g][0] % PER_NS) for g in devs}

    # common span and reference grid
    t0 = int(max(T[g][0] for g in devs)) - 2 * PER_NS
    t1 = int(min(T[g][-1] for g in devs))
    busy = np.stack([union_busy(df.start_ns.values[(df.device.values == d) & ~nccl],
                                (df.start_ns + df.dur_ns).values[(df.device.values == d) & ~nccl],
                                t0, t1, RES_NS) for d in devs])           # (G, N)
    m = busy.mean(0)
    cs_g = [np.concatenate([[0.0], np.cumsum(busy[i], dtype=np.float64)]) for i in range(G)]
    cs_m = np.concatenate([[0.0], np.cumsum(m, dtype=np.float64)])

    ref = devs[-1]
    Tk = T[ref][(T[ref] > t0 + 2 * PER_NS) & (T[ref] < t1 - 2 * PER_NS)]
    K = len(Tk)
    idx = {g: np.clip(np.round((Tk - T[g][0]) / 100001.0).astype(np.int64), 0, len(T[g]) - 1) for g in devs}
    Tg = {g: T[g][idx[g]] for g in devs}                                  # own timestamps
    cnt = {c: np.stack([C[g][c][idx[g]] for g in devs]) for c in ("sms_active", "tensor_active")}
    cdev = {c: cnt[c] - cnt[c].mean(0, keepdims=True) for c in cnt}

    def preds(lag_ns: int):
        # window ends at the timestamp (plus lag); indices on the 10 us grid
        j_own = {g: ((Tg[g] + lag_ns - t0) // RES_NS).astype(np.int64) for g in devs}
        j_com = ((Tk + lag_ns - t0) // RES_NS).astype(np.int64)
        full = np.stack([window_mean(cs_g[i], j_own[g]) for i, g in enumerate(devs)])
        art = np.stack([window_mean(cs_m, j_own[g]) for g in devs])
        ali = np.stack([window_mean(cs_g[i], j_com) for i, g in enumerate(devs)])
        return full, art, ali

    # lag scan on the stack mean (counter sms_active vs common-mode busy)
    best = None
    cm = cnt["sms_active"].mean(0)
    for lag_us in range(-args.lag_us, args.lag_us + 1, 10):
        full, _, _ = preds(lag_us * 1000)
        rr = r(full.mean(0), cm)
        if best is None or rr > best[1]:
            best = (lag_us, rr)
    lag_us, r_mean = best
    full, art, ali = preds(lag_us * 1000)
    dev = lambda x: x - x.mean(0, keepdims=True)
    fd, ad, ld = dev(full), dev(art), dev(ali)
    res = {
        "run": str(run), "tag": args.tag, "n_samples": int(K), "sample_phase_us": {k: v / 1e3 for k, v in phase.items()},
        "lag_us_kernel_to_counter": lag_us, "r_stack_mean_sms": r_mean,
        "rms_kernel_units": {"full": float(np.sqrt((fd ** 2).mean())),
                             "artifact_only": float(np.sqrt((ad ** 2).mean())),
                             "aligned_phase_only": float(np.sqrt((ld ** 2).mean()))},
        "counter_dev_rms_pct": {c: float(np.sqrt((cdev[c] ** 2).mean())) for c in cdev},
        "r_counter_dev_vs": {c: {"full": r(cdev[c], fd), "artifact_only": r(cdev[c], ad),
                                 "aligned_phase_only": r(cdev[c], ld)} for c in cdev},
        "r_per_gpu_sms": {"full": [r(cdev["sms_active"][i], fd[i]) for i in range(G)],
                          "artifact_only": [r(cdev["sms_active"][i], ad[i]) for i in range(G)],
                          "aligned_phase_only": [r(cdev["sms_active"][i], ld[i]) for i in range(G)]},
        "r_artifact_vs_aligned": r(ad, ld),
    }
    X = np.stack([ad.ravel(), ld.ravel()], 1); y = cdev["sms_active"].ravel()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    res["joint_fit_sms"] = {"beta_artifact": float(beta[0]), "beta_aligned": float(beta[1]),
                            "r2": float(1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
    # by band: 1 kHz-binned versions (10 samples)
    f = 10; M = (K // f) * f
    b = lambda x: x[:, :M].reshape(G, -1, f).mean(2)
    res["at_1ms"] = {"r_sms_full": r(b(cdev["sms_active"]), b(fd)), "r_sms_artifact": r(b(cdev["sms_active"]), b(ad)),
                     "r_sms_aligned": r(b(cdev["sms_active"]), b(ld)),
                     "rms_kernel_units": {"full": float(np.sqrt((b(fd) ** 2).mean())), "artifact_only": float(np.sqrt((b(ad) ** 2).mean())),
                                          "aligned_phase_only": float(np.sqrt((b(ld) ** 2).mean()))}}
    if args.segments:
        segj = json.load(open(args.segments))
        kmeta = json.load(open(next(run.glob(f"kernels_*{args.tag}.meta.json".replace("_*" + args.tag, "_*")))))
        epoch = kmeta["TARGET_INFO_SESSION_START_TIME"][0]["utcEpochNs"] / 1e9
        per = {}
        for sg in segj["segments"]:
            a = int((sg["t_start"] + 3.0 - epoch) * 1e9); bnd = int((sg["t_stop"] - 0.5 - epoch) * 1e9)
            w = (Tk >= a) & (Tk < bnd)
            if w.sum() < 1000:
                continue
            c = cdev["sms_active"][:, w]; F, A, L = fd[:, w], ad[:, w], ld[:, w]
            if c.std() == 0 or F.std() == 0:
                continue
            per[sg["name"]] = {"n": int(w.sum()), "counter_dev_rms_pct": float(np.sqrt((c ** 2).mean())),
                               "rms_kernel_units": {"full": float(np.sqrt((F ** 2).mean())), "artifact_only": float(np.sqrt((A ** 2).mean())),
                                                    "aligned_phase_only": float(np.sqrt((L ** 2).mean()))},
                               "r_sms_vs": {"full": r(c, F), "artifact_only": r(c, A) if A.std() > 0 else None,
                                            "aligned_phase_only": r(c, L) if L.std() > 0 else None}}
        res["per_segment"] = per
    (out / "phase_xcheck.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)); print("wrote", out)


if __name__ == "__main__":
    main()
