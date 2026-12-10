#!/usr/bin/env python3
"""Imbalance versus frequency, and the mitigation hardware the stack needs.

Usage: transient_study.py [--out ../results/power_analysis/transient]
                          [--fit ...fit_kernel_weights_capped.json]
                          [--skip-kernels] [--skip-subms]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vstack import transient as tx
from vstack.traces import PowerTrace

RUNS = {
    "dsv4pro_tp8": "../artifacts/dsv4pro_tp8",
    "dsv4pro_heavy": "../artifacts/dsv4pro_heavy",
    "burst_cal": "../artifacts/burst_cal_traces",
}
# windows that also have a kernel log locally, hence a reconstruction
KERNEL_WINDOWS = [("dsv4pro_tp8", "prefill"), ("dsv4pro_tp8", "decode"),
                  ("dsv4pro_tp8", "q90"), ("dsv4pro_heavy", "q150")]
SUBMS_WINDOWS = [("dsv4pro_tp8", "prefill"), ("dsv4pro_tp8", "decode")]

GUARDBANDS = {
    "5 % of 0.85 V": 0.05 * tx.V_DOMAIN,
    "10 % of 0.85 V": 0.10 * tx.V_DOMAIN,
    "Zou 0.2 V / 1 V, scaled": 0.20 * tx.V_DOMAIN,
}

F_BW_DECADES = [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
C_NODE = np.logspace(-7, -1, 25)        # 0.1 uF .. 100 mF node capacitance
RATINGS_W = [25.0, 50.0, 100.0, 172.0, 250.0, 500.0]
IDLE_THRESHOLD_W = 105.0

PHILLIPS_DUT2_QUADRANT_F = 8 * 1000e-6 + 27 * 330e-6 + 40 * 47e-6 + 238 * 4.7e-6
PHILLIPS_DUT2_A = 80.0
STILLWELL_NODE_F = 47e-6
STILLWELL_NODE_A = 0.600                 # peak measured board current

BW_BRACKET_HZ = {
    "board SC, light-load burst (25 kHz f_sw)": 25e3 / 5,
    "board SC, implied by measured node regulation (low, 300 mA mismatch)":
        1.0 / (2 * np.pi * ((0.090 - 0.044) / 0.300) * 47e-6),
    "board SC, implied by measured node regulation (high, 600 mA mismatch)":
        1.0 / (2 * np.pi * ((0.090 - 0.044) / 0.600) * 47e-6),
    "board SC, resonant point (250 kHz f_sw)": 250e3 / 5,
    "board SC, top of demonstrated range (2 MHz f_sw)": 2e6 / 5,
    "on-chip SC (250 MHz x 10 phases, 1.5 ns loop delay)": 250e6 / 5,
}

REFERENCE_TRANSIENTS = {
    "Gan 2024, 1000 A ML ASIC, 800 A step": {
        "dv_pp_v": 0.098316, "di_a": 800.0, "v_rail_v": 0.8,
        "effective_uohm": round(1e6 * 0.098316 / 800.0, 1),
        "cite": "[HW]; production board with real ASIC, "
                "step faster than the VR bandwidth so this is PDN + VR together",
    },
    "Tong 2016, on-chip 4-way stack, static ripple": {
        "dv_pp_v": 0.025, "v_rail_v": 0.8,
        "cite": "[HW]; 18 mV with hybrid control on",
    },
    "Stillwell 2020, board 4-way stack, 2 heavy / 2 idle": {
        "dv_pp_v": 0.090, "v_rail_v": 5.0,
        "cite": "[HW]; 44 mV balanced, 70 mV load step",
    },
}

STANDING_LOSS_FRACTION = {
    "fixed-frequency resonant, measured at zero mismatch": (0.029, 0.050),
    "hysteretic light-load control": (0.009, 0.015),
}

F_BW = np.array(sorted(set(np.logspace(0, 8, 33)).union(F_BW_DECADES)
                       .union(BW_BRACKET_HZ.values())))
IMPLIED_BW_HZ = (BW_BRACKET_HZ["board SC, implied by measured node regulation "
                               "(low, 300 mA mismatch)"],
                 BW_BRACKET_HZ["board SC, implied by measured node regulation "
                               "(high, 600 mA mismatch)"])


def _fi(f_hz: float) -> int:
    """Index of an exact bandwidth in F_BW."""
    return int(np.argmin(np.abs(F_BW - f_hz)))


def loaded_stretch(cm: np.ndarray) -> slice:
    """Longest run of samples above the window's mid-level."""
    lo, hi = np.percentile(cm, [5, 95])
    if hi - lo < 0.25 * np.median(cm):
        return slice(0, len(cm))
    m = cm > 0.5 * (lo + hi)
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if not len(s):
        return slice(0, len(cm))
    k = int(np.argmax(e - s))
    return slice(int(s[k]), int(e[k]))


def _excursion_stats(dev, dt, threshold_w) -> dict:
    """How often, and for how long, the differential exceeds a threshold."""
    d = tx.excursion_durations(dev, dt, threshold_w)
    return {
        "n_events": int(len(d)),
        "duty": round(float((np.abs(dev) > threshold_w).any(axis=1).mean()), 5),
        "median_ms": round(float(np.median(d) * 1e3), 1) if len(d) else None,
        "max_ms": round(float(d.max() * 1e3), 1) if len(d) else None,
    }


def _cum_at(f, psd, corners) -> dict:
    """Fraction of a PSD's variance carried below each corner frequency."""
    ff, cum = tx.cumulative_fraction(f, psd)
    return {f"{c} Hz": round(float(np.interp(c, ff, cum)), 3) for c in corners}


def measured_window(trace: PowerTrace, tag: str) -> dict:
    w = trace.window(tag)
    dt = float(np.median(np.diff(w.t)))
    fs = 1.0 / dt
    dev, cm = tx.differential(w.power)
    static = dev.mean(axis=0)
    ac = dev - static
    nper = min(512, max(32, len(w.t) // 4 * 2))
    f, psd = tx.differential_spectrum(ac, fs, nper)
    fc, psd_cm = tx.welch(cm, fs, nper)

    sl = loaded_stretch(cm)
    dev_s, cm_s = tx.differential(w.power[sl])
    ac_s = dev_s - dev_s.mean(axis=0)

    out = {
        "n_samples": int(len(w.t)), "fs_hz": round(fs, 3),
        "duration_s": round(float(w.t[-1] - w.t[0]), 1),
        "mean_w_per_gpu": round(float(cm.mean()), 1),
        "common_mode_rms_w": round(float(cm.std()), 2),
        "static_offset_w": [round(float(x), 2) for x in static],
        "static_offset_mad_w": round(float(np.abs(static).mean()), 2),
        "ac_differential_rms_w": round(float(ac.std()), 2),
        "abs_dev_p99_w": round(float(np.percentile(np.abs(dev), 99)), 1),
        "abs_dev_p99p9_w": round(float(np.percentile(np.abs(dev), 99.9)), 1),
        "abs_dev_max_w": round(float(np.abs(dev).max()), 1),
        "excursions_over_100w": _excursion_stats(dev, dt, 100.0),
        "excursions_over_50w": _excursion_stats(dev, dt, 50.0),
        "differential_var_over_common_var": round(
            float(ac.var() / max(cm.var(), 1e-12)), 4),
        "band_f50_hz": round(tx.band_frequency(f, psd, 0.50), 3),
        "band_f90_hz": round(tx.band_frequency(f, psd, 0.90), 3),
        "band_f99_hz": round(tx.band_frequency(f, psd, 0.99), 3),
        "ac_variance_fraction_below": _cum_at(f, psd, (0.1, 1.0, 5.0)),
        "common_mode_variance_fraction_below": _cum_at(fc, psd_cm,
                                                       (0.1, 1.0, 5.0)),
        "psd_0p1_1hz_w2_per_hz": round(
            float(psd[(f > 0.1) & (f < 1)].mean()), 3),
        "psd_5_9hz_w2_per_hz": round(float(psd[(f > 5) & (f < 9)].mean()), 3),
        "steady": {
            "n_samples": int(dev_s.shape[0]),
            "mean_w_per_gpu": round(float(cm_s.mean()), 1),
            "ac_differential_rms_w": round(float(ac_s.std()), 2),
            "static_offset_mad_w": round(
                float(np.abs(dev_s.mean(axis=0)).mean()), 2),
            "abs_dev_max_w": round(float(np.abs(dev_s).max()), 1),
        },
    }
    return out, {"f": f, "psd": psd, "f_cm": fc, "psd_cm": psd_cm,
                 "dev": dev, "dt": dt, "cm": cm}


def meter_noise_floor(trace: PowerTrace) -> dict:
    """Differential seen by the meter with the GPUs idle."""
    cm = trace.stack_mean()
    m = cm < IDLE_THRESHOLD_W
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if not len(s):
        return {}
    k = int(np.argmax(e - s))
    seg = trace.between(trace.t[s[k]], trace.t[e[k] - 1])
    if len(seg.t) < 256:
        return {}
    dev, c = tx.differential(seg.power)
    ac = dev - dev.mean(axis=0)
    fs = 1.0 / float(np.median(np.diff(seg.t)))
    f, psd = tx.differential_spectrum(ac, fs, 512)
    return {
        "n_samples": int(len(seg.t)),
        "mean_w_per_gpu": round(float(c.mean()), 1),
        "ac_differential_rms_w": round(float(ac.std()), 3),
        "per_gpu_rms_w": [round(float(x), 3) for x in ac.std(axis=0)],
        "psd_0p1_1hz_w2_per_hz": round(float(psd[(f > 0.1) & (f < 1)].mean()), 5),
        "psd_5_9hz_w2_per_hz": round(float(psd[(f > 5) & (f < 9)].mean()), 5),
    }


def read_skew_control(trace: PowerTrace, tag: str) -> dict:
    """Could the measured differential be an artefact of sequential NVML reads?"""
    w = trace.window(tag)
    dt = float(np.median(np.diff(w.t)))
    dev, cm = tx.differential(w.power)
    ac = dev - dev.mean(axis=0)
    slew = np.gradient(cm, dt)
    taus, resid = [], np.zeros_like(ac)
    for g in range(ac.shape[1]):
        a = np.polyfit(slew, ac[:, g], 1)
        resid[:, g] = ac[:, g] - np.polyval(a, slew)
        taus.append(-a[0] * 1e3)
    return {
        "common_mode_slew_rms_w_per_s": round(float(slew.std()), 1),
        "ac_differential_rms_w": round(float(ac.std()), 2),
        "ac_differential_rms_after_removal_w": round(float(resid.std()), 2),
        "variance_explained": round(float(1 - resid.var() / ac.var()), 4),
        "implied_read_lag_ms": [round(float(x), 2) for x in taus],
    }


def validate(rec, trace: PowerTrace, agg_ms=50.0) -> dict:
    """Score the reconstruction against the meter where both exist."""
    P, t = rec["power"], rec["t_wall"]
    k = max(1, int(round(agg_ms / rec["bin_ms"])))
    n = (len(P) // k) * k
    pa = P[:n].reshape(-1, k, P.shape[1]).mean(axis=1)
    ta = t[:n].reshape(-1, k).mean(axis=1)
    meas = np.stack([np.interp(ta, trace.t, trace.power[:, trace.gpus.index(str(g))])
                     for g in range(P.shape[1])], axis=1)

    dk, ck = tx.differential(pa)
    dm, cm = tx.differential(meas)
    ack, acm = dk - dk.mean(axis=0), dm - dm.mean(axis=0)
    fs = 1.0 / (agg_ms / 1e3)
    nper = min(512, max(32, len(ta) // 4 * 2))
    fkf, pk = tx.differential_spectrum(ack, fs, nper)
    fmf, pm = tx.differential_spectrum(acm, fs, nper)
    bands = [(0.05, 0.5), (0.5, 2.0), (2.0, 5.0), (5.0, 9.0)]

    return {
        "agg_ms": agg_ms, "n_bins": int(len(ta)),
        "kernel_span_s": round(float(t[-1] - t[0]), 1),
        "total_power": {
            "measured_mean_w": round(float(meas.mean()), 1),
            "reconstructed_mean_w": round(float(pa.mean()), 1),
            "mae_w": round(float(np.abs(meas - pa).mean()), 2),
            "energy_ratio": round(float(pa.sum() / meas.sum()), 3),
            "mean_r": round(float(np.mean([np.corrcoef(meas[:, g], pa[:, g])[0, 1]
                                           for g in range(pa.shape[1])])), 3),
            "common_mode_r": round(float(np.corrcoef(cm, ck)[0, 1]), 3),
        },
        "differential": {
            "measured_ac_rms_w": round(float(acm.std()), 2),
            "reconstructed_ac_rms_w": round(float(ack.std()), 2),
            "rms_ratio": round(float(ack.std() / max(acm.std(), 1e-9)), 3),
            "mean_corr_per_gpu": round(float(np.mean(
                [np.corrcoef(acm[:, g], ack[:, g])[0, 1]
                 for g in range(pa.shape[1])])), 3),
            "psd_ratio_by_band": {
                f"{a}-{b} Hz": round(float(pk[(fkf >= a) & (fkf < b)].mean()
                                           / max(pm[(fmf >= a) & (fmf < b)].mean(), 1e-12)), 4)
                for a, b in bands},
            "measured_psd_by_band_w2_per_hz": {
                f"{a}-{b} Hz": round(float(pm[(fmf >= a) & (fmf < b)].mean()), 3)
                for a, b in bands},
            "reconstructed_psd_by_band_w2_per_hz": {
                f"{a}-{b} Hz": round(float(pk[(fkf >= a) & (fkf < b)].mean()), 4)
                for a, b in bands},
        },
    }


def kernel_spectrum(rec) -> dict:
    dev, cm = tx.differential(rec["power"])
    ac = dev - dev.mean(axis=0)
    fs = 1e3 / rec["bin_ms"]
    nper = min(65536, max(256, len(ac) // 8 * 2))
    f, psd = tx.differential_spectrum(ac, fs, nper)
    bands = [(1, 10), (10, 50), (50, 200), (200, 500)]
    return {
        "bin_ms": rec["bin_ms"], "n_bins": int(len(ac)),
        "nyquist_hz": fs / 2,
        "reconstructed_mean_w": round(float(rec["power"].mean()), 1),
        "reconstructed_p999_w": round(float(np.percentile(rec["power"], 99.9)), 1),
        "reconstructed_max_w": round(float(rec["power"].max()), 1),
        "ac_differential_rms_w": round(float(ac.std()), 2),
        "abs_dev_p99_w": round(float(np.percentile(np.abs(dev), 99)), 1),
        "abs_dev_max_w": round(float(np.abs(dev).max()), 1),
        "psd_by_band_w2_per_hz": {
            f"{a}-{b} Hz": round(float(psd[(f >= a) & (f < b)].mean()), 4)
            for a, b in bands if b <= fs / 2},
    }, (f, psd, dev)


def stillwell_crosscheck() -> dict:
    """Back out a balancer loop bandwidth from the one measured stacked node."""
    c_node, f_sw = STILLWELL_NODE_F, 250e3
    v_floor, v_loaded = 0.044, 0.090
    out = {
        "source": "[HW]",
        "c_node_f": c_node, "f_sw_hz": f_sw,
        "v_balanced_v": v_floor, "v_two_heavy_two_idle_v": v_loaded,
        "excess_over_balanced_v": round(v_loaded - v_floor, 4),
        "implied_f_bw_hz": {}, "implied_f_sw_over_f_bw": {},
    }
    for name, i_mis in [("idle boards at 0 A (deviation basis, 300 mA)", 0.300),
                        ("all of one board's current unmatched (600 mA)", 0.600)]:
        z = (v_loaded - v_floor) / i_mis
        f_bw = 1.0 / (2 * np.pi * z * c_node)
        out["implied_f_bw_hz"][name] = round(float(f_bw), 1)
        out["implied_f_sw_over_f_bw"][name] = round(float(f_sw / f_bw), 1)
    return out


def model_selfcheck(seed: int = 0) -> dict:
    """Verify the node solver against two independent references."""
    rng = np.random.default_rng(seed)
    T, dt = 20000, 1e-3
    di = np.zeros((T, 2))
    di[:, 0] = rng.standard_normal(T) * 20.0
    di[:, 1] = -di[:, 0]
    out = {"fft_cross_check": {}, "step_response": {}}
    for f_bw, c in [(10.0, 1e-3), (1e3, 1e-4), (1e5, 1e-5)]:
        p = tx.NodeParams(f_bw, 1e9, c)
        td = float(tx.node_response(di, dt, p)["v_max"].max())
        fft = float(np.abs(tx.node_response_linear(di, dt, p)).max())
        out["fft_cross_check"][f"f_bw {f_bw:g} Hz, C {c:g} F"] = {
            "time_domain_v": td, "fft_v": fft,
            "relative_difference": round(abs(td - fft) / td, 5)}
    for f_bw, c in [(1e2, 1e-3), (1e3, 1e-3)]:
        p = tx.NodeParams(f_bw, 1e9, c)
        step = np.full((5000, 1), 100.0)
        td = float(tx.node_response(step, dt, p)["v_max"].max())
        out["step_response"][f"100 A step, f_bw {f_bw:g} Hz, C {c:g} F"] = {
            "time_domain_v": td, "analytic_v": 100.0 * p.z_plateau_ohm,
            "relative_difference": round(
                abs(td - 100.0 * p.z_plateau_ohm) / td, 12)}
    return out


def sizing(di, dt, label, p_rated_w=None) -> dict:
    """The three sizing quantities, in the order they constrain the design."""
    peak_w = float(np.abs(di).max() * tx.V_DOMAIN)
    if p_rated_w is None:
        p_rated_w = max(250.0, 1.2 * peak_w)
    q, qclip = tx.charge_deficit(di, dt, F_BW)
    m = tx.sizing_map(di, dt, F_BW, C_NODE, p_rated_w)
    out = {
        "excitation": label, "dt_s": dt, "n_samples": int(di.shape[0]),
        "balancer_rating_w": round(p_rated_w, 1),
        "differential_w": {
            "rms": round(float(di.std() * tx.V_DOMAIN), 2),
            "p99": round(float(np.percentile(np.abs(di), 99) * tx.V_DOMAIN), 1),
            "p99p9": round(float(np.percentile(np.abs(di), 99.9) * tx.V_DOMAIN), 1),
            "max": round(peak_w, 1),
        },
        "differential_a": {
            "rms": round(float(di.std()), 2),
            "p99": round(float(np.percentile(np.abs(di), 99)), 1),
            "p99p9": round(float(np.percentile(np.abs(di), 99.9)), 1),
            "max": round(float(np.abs(di).max()), 1),
        },
        "target_impedance_uohm": {
            gb: {q_: round(1e6 * budget / max(float(np.percentile(np.abs(di), p)
                                                    if p < 100 else np.abs(di).max()), 1e-9), 1)
                 for q_, p in [("p99", 99), ("p99.9", 99.9), ("max", 100)]}
            for gb, budget in GUARDBANDS.items()},
        # The governing product: 2*pi*f_bw*C >= I_peak / dV_budget.
        "required_f_bw_times_c_f_hz": {
            gb: round(float(np.abs(di).max() / (2 * np.pi * budget)), 1)
            for gb, budget in GUARDBANDS.items()},
        "charge_deficit": {
            "f_bw_hz": [float(x) for x in F_BW],
            "q_coulomb": [float(x) for x in q],
            "clip_fraction": [float(x) for x in qclip],
        },
        "f_bw_hz": [float(x) for x in F_BW],
        "c_node_f": [float(x) for x in C_NODE],
        "v_max_v": m["v_max"].tolist(),
        "clip_fraction": m["clip_fraction"].tolist(),
        "min_c_for_guardband_f": {},
    }
    for name, budget in GUARDBANDS.items():
        out["min_c_for_guardband_f"][name] = {
            f"{fb:.0f} Hz": float(q[_fi(fb)] / budget) for fb in F_BW_DECADES}
    out["min_c_at_hardware_bandwidths_f"] = {
        gb: {k: float(q[_fi(v)] / budget) for k, v in BW_BRACKET_HZ.items()}
        for gb, budget in GUARDBANDS.items()}
    out["required_f_bw_at_capacitance_anchors_hz"] = {}
    for cname, cval in [
            ("Phillips 2025 board decap scaled by current",
             PHILLIPS_DUT2_QUADRANT_F / PHILLIPS_DUT2_A * (300.0 / tx.V_DOMAIN)),
            ("Stillwell 2020 stacked-node cap scaled by current",
             STILLWELL_NODE_F / STILLWELL_NODE_A * (300.0 / tx.V_DOMAIN)),
            ("1 mF", 1e-3), ("10 mF", 1e-2)]:
        row = {}
        for gb, budget in GUARDBANDS.items():
            need_q = budget * cval
            ok = q <= need_q
            row[gb] = float(F_BW[np.argmax(ok)]) if ok.any() else None
        out["required_f_bw_at_capacitance_anchors_hz"][cname] = {
            "c_f": cval, "f_bw_hz": row}
    # Standing loss the rating costs, at the measured board-scale fractions.
    out["balancer_standing_loss_w_per_gpu"] = {
        k: [round(p_rated_w * lo, 2), round(p_rated_w * hi, 2)]
        for k, (lo, hi) in STANDING_LOSS_FRACTION.items()}
    return out


def rating_study(di, dt, label, sized, f_bw=None) -> dict:
    """What the balancer rating buys, at an operating point that otherwise meets the 5 % guardband."""
    if f_bw is None:
        f_bw = BW_BRACKET_HZ["board SC, top of demonstrated range (2 MHz f_sw)"]
    c_node = sized["min_c_at_hardware_bandwidths_f"]["5 % of 0.85 V"][
        "board SC, top of demonstrated range (2 MHz f_sw)"]
    grid = [tx.NodeParams(f_bw, r, c_node) for r in RATINGS_W]
    r = tx.node_response(di, dt, grid)
    return {
        "excitation": label, "f_bw_hz": f_bw, "c_node_f": c_node,
        "c_note": "sized from the charge curve to meet 5 % at this bandwidth",
        "abs_differential_p99_w": round(float(np.percentile(np.abs(di), 99)
                                              * tx.V_DOMAIN), 1),
        "abs_differential_max_w": round(float(np.abs(di).max() * tx.V_DOMAIN), 1),
        "guardband_5pct_mv": round(GUARDBANDS["5 % of 0.85 V"] * 1e3, 1),
        "by_rating": {
            f"{w:.0f} W": {
                "v_max_mv": round(float(r["v_max"][i].max() * 1e3), 3),
                "clip_fraction": round(float(r["clip_fraction"][i].max()), 5),
                "i_bal_peak_a": round(float(r["i_bal_peak"][i].max()), 1),
                "standing_loss_w": {
                    k: [round(w * lo, 2), round(w * hi, 2)]
                    for k, (lo, hi) in STANDING_LOSS_FRACTION.items()},
            } for i, w in enumerate(RATINGS_W)},
    }


def desync_study(run_dir, tag, prices, idle, bin_ms, cache) -> dict:
    """Sub-millisecond differential bound, and how long ranks stay out of step."""
    coll = {k: 0 for k in prices if k.startswith("ncclDevKernel")}
    groups = {k: (0 if k in coll else 1) for k in prices}
    rec = tx.reconstruct(run_dir, tag, prices, idle, bin_ms, cache_dir=cache,
                         groups=groups, n_groups=2)
    dev, cm = tx.differential(rec["power"])
    dt = bin_ms / 1e3
    nccl, comp = rec["chan"][:, :, 0], rec["chan"][:, :, 1]
    busy_compute = comp > 0.5 * comp[comp > 0].mean() if (comp > 0).any() else comp > 0
    n_busy = busy_compute.sum(axis=1)
    desync = (n_busy > 0) & (n_busy < busy_compute.shape[1])
    runs = tx.excursion_durations(desync[:, None].astype(float), dt, 0.5)

    thr = {}
    for w in (25.0, 50.0, 100.0, 200.0):
        d = tx.excursion_durations(dev, dt, w)
        thr[f">{w:.0f} W"] = {
            "n_events": int(len(d)),
            "rate_per_s": round(float(len(d) / (len(dev) * dt)), 2),
            "median_ms": round(float(np.median(d) * 1e3), 3) if len(d) else None,
            "p99_ms": round(float(np.percentile(d, 99) * 1e3), 3) if len(d) else None,
            "max_ms": round(float(d.max() * 1e3), 3) if len(d) else None,
            "duty": round(float((np.abs(dev) > w).any(axis=1).mean()), 5),
        }
    return {
        "bin_ms": bin_ms, "n_bins": int(len(dev)),
        "span_s": round(float(len(dev) * dt), 1),
        "collective_busy_fraction": round(float((nccl > 0).mean()), 4),
        "compute_busy_fraction": round(float((comp > 0).mean()), 4),
        "desync_duty": round(float(desync.mean()), 4),
        "desync_run_ms": {
            "n": int(len(runs)),
            "median": round(float(np.median(runs) * 1e3), 3) if len(runs) else None,
            "p90": round(float(np.percentile(runs, 90) * 1e3), 3) if len(runs) else None,
            "p99": round(float(np.percentile(runs, 99) * 1e3), 3) if len(runs) else None,
            "max": round(float(runs.max() * 1e3), 3) if len(runs) else None,
        },
        "abs_dev_max_w": round(float(np.abs(dev).max()), 1),
        "abs_dev_p999_w": round(float(np.percentile(np.abs(dev), 99.9)), 1),
        "excursion_durations": thr,
    }, rec


_I_DOMAIN = 300.0 / tx.V_DOMAIN          # 353 A, a loaded H200 domain
_CAP_ANCHORS = [
    (PHILLIPS_DUT2_QUADRANT_F / PHILLIPS_DUT2_A * _I_DOMAIN,
     "Phillips 2025 board decap, scaled by current (88 mF)"),
    (STILLWELL_NODE_F / STILLWELL_NODE_A * _I_DOMAIN,
     "Stillwell 2020 stacked-node cap, scaled by current (28 mF)"),
]


def figures(out_dir, meas_spec, kern_spec, val, size_cases, rating_cases,
            desync, floor):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from vstack import plots as P

    out_dir = Path(out_dir)

    # --- 1. common mode vs differential -----------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    keys = [k for k in meas_spec if k in ("dsv4pro_tp8/prefill", "dsv4pro_tp8/decode",
                                          "dsv4pro_tp8/q90", "dsv4pro_heavy/q150")]
    cols = [P.BLUE, P.ORANGE, "#4a9e5c", "#8f5fbf"]
    for ax, which, ttl in [(axes[0], "psd_cm", "common mode (stack mean)"),
                           (axes[1], "psd", "differential (per-GPU deviation)")]:
        for c, k in zip(cols, keys):
            s = meas_spec[k]
            f = s["f_cm"] if which == "psd_cm" else s["f"]
            m = f > 0
            ax.loglog(f[m], s[which][m], color=c, lw=1.3, label=k.split("/")[1])
        if which == "psd" and floor is not None:
            m = floor["f"] > 0
            ax.loglog(floor["f"][m], floor["psd"][m], color=P.MUTED, lw=1.0,
                      ls="--", label="idle meter floor")
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("PSD (W²/Hz)")
        ax.set_title(ttl, loc="left")
        ax.set_ylim(1e-3, 1e6)
    axes[1].legend(ncol=2, fontsize=8)
    fig.savefig(out_dir / "differential_vs_common.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    ax = axes[0]
    cmap = dict(zip(keys, cols))
    for k in keys:
        s = meas_spec[k]
        m = s["f"] > 0
        ax.loglog(s["f"][m], s["psd"][m], color=cmap[k], lw=1.4,
                  label=f"{k.split('/')[1]} (meter)")
    for k, spec in kern_spec.items():
        base = k.split(" @")[0]
        if base not in cmap:
            continue
        f, psd = spec["f"], spec["psd"]
        m = f > 0
        ax.loglog(f[m], psd[m], color=cmap[base], lw=0.9,
                  ls="--" if " @" in k else ":", alpha=0.8)
    ax.axvspan(10, 5000, color=P.GRID, alpha=0.5, zorder=0)
    ax.text(300, 3e5, "meter blind\n(kernel model only)", fontsize=8,
            color=P.INK2, ha="center", va="top")
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("differential PSD (W²/Hz)")
    ax.set_title("solid: 20 Hz meter   dotted: kernel model 1 ms   "
                 "dashed: 0.1 ms", loc="left", fontsize=9)
    ax.set_ylim(1e-4, 1e6)
    ax.legend(fontsize=8)

    ax = axes[1]
    for c, k in zip(cols, keys):
        s = meas_spec[k]
        f, cum = tx.cumulative_fraction(s["f"], s["psd"])
        m = f > 0
        ax.semilogx(f[m], cum[m], color=c, lw=1.4, label=k.split("/")[1])
    ax.axhline(0.9, color=P.MUTED, lw=0.8, ls="--")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("cumulative fraction of AC differential variance")
    ax.set_title("measured band only (0.01–10 Hz)", loc="left")
    ax.set_ylim(0, 1.02)
    fig.savefig(out_dir / "imbalance_vs_frequency.png", dpi=200)
    plt.close(fig)

    # --- 3. reconstruction validation -------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
    tags = list(val)
    x = np.arange(len(tags))
    ax = axes[0]
    ax.bar(x - 0.2, [val[t]["total_power"]["mean_r"] for t in tags], 0.38,
           color=P.BLUE, label="total power, per-GPU r")
    ax.bar(x + 0.2, [abs(val[t]["differential"]["mean_corr_per_gpu"]) for t in tags],
           0.38, color=P.ORANGE, label="differential, |r| per GPU")
    ax.set_xticks(x); ax.set_xticklabels([t.split("/")[1] for t in tags], fontsize=8)
    ax.set_ylabel("correlation at 50 ms"); ax.set_ylim(0, 1.05)
    ax.set_title("what the reconstruction reproduces", loc="left")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.bar(x - 0.2, [val[t]["differential"]["measured_ac_rms_w"] for t in tags],
           0.38, color=P.BLUE, label="measured")
    ax.bar(x + 0.2, [val[t]["differential"]["reconstructed_ac_rms_w"] for t in tags],
           0.38, color=P.ORANGE, label="kernel model")
    ax.set_xticks(x); ax.set_xticklabels([t.split("/")[1] for t in tags], fontsize=8)
    ax.set_ylabel("AC differential rms at 50 ms (W)")
    ax.set_title("differential amplitude in the overlap band", loc="left")
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "reconstruction_validation.png", dpi=200)
    plt.close(fig)

    shown = list(size_cases)[:3]
    n = len(shown)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 3.6), layout="constrained",
                             squeeze=False)
    for ax, label in zip(axes[0], shown):
        s = size_cases[label]
        V = np.array(s["v_max_v"]) * 1e3
        f = np.array(s["f_bw_hz"]); c = np.array(s["c_node_f"]) * 1e6
        pcm = ax.pcolormesh(f, c, np.log10(np.maximum(V.T, 1e-3)),
                            cmap="Blues_r", shading="nearest", vmin=-1, vmax=4)
        cs = ax.contour(f, c, V.T, levels=[b * 1e3 for b in GUARDBANDS.values()],
                        colors=[P.INK, "#c0392b", P.ORANGE], linewidths=1.3)
        ax.clabel(cs, fmt=lambda v: f"{v:.0f} mV", fontsize=7, inline_spacing=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(f.min(), f.max()); ax.set_ylim(c.min(), c.max())
        ax.set_xlabel("balancer bandwidth (Hz)")
        ax.set_ylabel("node capacitance (µF)")
        ax.set_title(label, loc="left", fontsize=9)
        for cval, note in _CAP_ANCHORS:
            ax.axhline(cval * 1e6, color=P.MUTED, lw=0.9, ls="--")
        for v in IMPLIED_BW_HZ:
            ax.axvline(v, color=P.BLUE, lw=1.1, ls="-", alpha=0.9, zorder=3)
        for k, v in BW_BRACKET_HZ.items():
            if "implied" not in k:
                ax.axvline(v, color=P.BASE, lw=0.8, ls=":", zorder=3)
        ax.grid(False)
    axes[0][0].text(1.5, _CAP_ANCHORS[0][0] * 1e6 * 1.3,
                    "board decap anchors (88 / 28 mF)", fontsize=6.5, color=P.INK2)
    axes[0][0].text(1.5, 0.3, "blue: bandwidth implied by the one measured "
                    "stacked node;  dotted: published f_sw/5",
                    fontsize=6.5, color=P.INK2)
    fig.colorbar(pcm, ax=axes[0][-1], label="log₁₀ max |ΔV| (mV)")
    fig.savefig(out_dir / "sizing_map.png", dpi=200)
    plt.close(fig)

    if desync:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
        ax = axes[0]
        for c, (k, d) in zip(cols, desync.items()):
            ws = [25, 50, 100, 200]
            duty = [d["excursion_durations"][f">{w} W"]["duty"] for w in ws]
            ax.semilogy(ws, np.maximum(duty, 1e-6), "o-", color=c, lw=1.3,
                        label=k.split("/")[1])
        ax.set_xlabel("differential threshold (W)")
        ax.set_ylabel("fraction of time above threshold")
        ax.set_title(f"sub-ms differential duty cycle", loc="left")
        ax.legend(fontsize=8)

        ax = axes[1]
        for c, (k, d) in zip(cols, desync.items()):
            ws = [25, 50, 100, 200]
            med = [d["excursion_durations"][f">{w} W"]["median_ms"] or np.nan
                   for w in ws]
            p99 = [d["excursion_durations"][f">{w} W"]["p99_ms"] or np.nan
                   for w in ws]
            ax.semilogy(ws, med, "o-", color=c, lw=1.3, label=f"{k.split('/')[1]} median")
            ax.semilogy(ws, p99, "s--", color=c, lw=1.0, alpha=0.7,
                        label=f"{k.split('/')[1]} p99")
        ax.set_xlabel("differential threshold (W)")
        ax.set_ylabel("excursion duration (ms)")
        ax.set_title("how long an imbalance event lasts", loc="left")
        ax.legend(fontsize=7, ncol=2)
        fig.savefig(out_dir / "worst_case_bound.png", dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6), layout="constrained")
    ax = axes[0]
    for c, (label, s) in zip(cols + ["#c0392b", P.MUTED], size_cases.items()):
        cd = s["charge_deficit"]
        f = np.array(cd["f_bw_hz"]); q = np.array(cd["q_coulomb"])
        ok = np.array(cd["clip_fraction"]) == 0
        ax.loglog(f[ok], q[ok] * 1e6, color=c, lw=1.4,
                  label=label.replace("\n", " "))
    ax.set_xlim(F_BW.min(), F_BW.max())
    ax.set_xlabel("balancer bandwidth (Hz)")
    ax.set_ylabel("peak charge deficit Q (µC)")
    ax.set_title("charge the node capacitance must hold", loc="left")
    ax.legend(fontsize=7)

    ax = axes[1]
    budget = GUARDBANDS["5 % of 0.85 V"]
    for c, (label, s) in zip(cols + ["#c0392b", P.MUTED], size_cases.items()):
        cd = s["charge_deficit"]
        f = np.array(cd["f_bw_hz"]); q = np.array(cd["q_coulomb"])
        ok = np.array(cd["clip_fraction"]) == 0
        ax.loglog(f[ok], q[ok] / budget * 1e6, color=c, lw=1.4,
                  label=label.replace("\n", " "))
    for cval, note in _CAP_ANCHORS:
        ax.axhline(cval * 1e6, color=P.MUTED, lw=1.0, ls="--")
        ax.text(1.3, cval * 1e6 * 1.3, note, fontsize=6.5, color=P.INK2)
    ax.axvspan(*IMPLIED_BW_HZ, color=P.BLUE_150, alpha=0.5, zorder=0)
    for k, v in BW_BRACKET_HZ.items():
        if "implied" not in k:
            ax.axvline(v, color=P.BASE, lw=0.8, ls=":")
    ax.set_xlim(F_BW.min(), F_BW.max())
    ax.text(IMPLIED_BW_HZ[1] * 1.4, ax.get_ylim()[0] * 3,
            "shaded: bandwidth implied by the one\nmeasured stacked node (22–44 kHz)\n"
            "dotted: published f_sw/5",
            fontsize=6.5, color=P.INK2)
    ax.set_xlabel("balancer bandwidth (Hz)")
    ax.set_ylabel("node capacitance required (µF)")
    ax.set_title("C = Q / ΔV at the 5 % (42.5 mV) guardband", loc="left")
    fig.savefig(out_dir / "charge_vs_bandwidth.png", dpi=200)
    plt.close(fig)

    i_peak = max(s["differential_a"]["max"] for s in size_cases.values())
    i_meas = [s["differential_a"]["max"] for k, s in size_cases.items()
              if k.startswith("measured")][0]
    fig, ax = plt.subplots(figsize=(6.4, 3.5), layout="constrained")
    f = np.logspace(-2, 7, 500)
    for c, (fb, cn) in zip([P.BLUE, P.ORANGE, "#4a9e5c", P.INK],
                           [(1e3, 1e-2), (1e4, 1e-2), (1e5, 1e-2), (1e6, 1e-3)]):
        p = tx.NodeParams(fb, 250.0, cn)
        ax.loglog(f, tx.node_impedance(f, p) * 1e6, color=c, lw=1.3,
                  label=f"f_bw {fb:.0g} Hz, C {cn*1e3:.0f} mF "
                        f"(Z₀ {p.z_plateau_ohm*1e6:.0f} µΩ)")
    i_p99 = [s["differential_a"]["p99"] for k, s in size_cases.items()
             if k.startswith("measured")][0]
    zg = REFERENCE_TRANSIENTS["Gan 2024, 1000 A ML ASIC, 800 A step"]["effective_uohm"]
    for i, name, xt, col in [
            (i_p99, f"5 % at the measured p99 differential ({i_p99:.0f} A)",
             2e-2, P.INK2),
            (i_meas, f"5 % at the measured peak ({i_meas:.0f} A)", 2e-2, P.INK2),
            (i_peak, f"5 % at the kernel-bound peak ({i_peak:.0f} A)", 4e2, P.INK2)]:
        z = GUARDBANDS["5 % of 0.85 V"] / i * 1e6
        ax.axhline(z, color=P.MUTED, lw=0.8, ls="--")
        ax.text(xt, z * 1.25, f"{name}: {z:.0f} µΩ", fontsize=7, color=col)
    ax.axhline(zg, color="#c0392b", lw=1.0, ls="-.")
    ax.text(4e2, zg / 2.4,
            f"conventional 1000 A PDN, measured 800 A step: {zg:.0f} µΩ (Gan 2024)",
            fontsize=7, color="#c0392b")
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("|Z_node| (µΩ)")
    ax.set_title("node transimpedance vs balancer/decap sizing", loc="left")
    ax.legend(fontsize=7.5)
    fig.savefig(out_dir / "node_impedance.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results/power_analysis/transient")
    ap.add_argument("--fit", default="../results/power_analysis/burst_cal/"
                                     "fit_kernel_weights_capped.json")
    ap.add_argument("--fit-uncapped",
                    default="../results/power_analysis/burst_cal/fit_kernel_weights.json")
    ap.add_argument("--cache", default="../artifacts/cache")
    ap.add_argument("--bin-ms", type=float, default=1.0)
    ap.add_argument("--subms-bin-ms", type=float, default=0.1)
    ap.add_argument("--skip-kernels", action="store_true")
    ap.add_argument("--skip-subms", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {
        "v_domain_v": tx.V_DOMAIN, "n_stack": tx.N_STACK,
        "guardbands_v": {k: round(v, 4) for k, v in GUARDBANDS.items()},
        "sources": {"runs": RUNS, "prices": args.fit,
                    "prices_uncapped": args.fit_uncapped},
        "model_selfcheck": model_selfcheck(),
        "measured_balancer_bandwidth_crosscheck": stillwell_crosscheck(),
    }
    xc = res["measured_balancer_bandwidth_crosscheck"]
    print("balancer bandwidth implied by the one measured stacked node: "
          + ", ".join(f"{v/1e3:.1f} kHz ({k.split('(')[0].strip()})"
                      for k, v in xc["implied_f_bw_hz"].items()))
    sc = res["model_selfcheck"]
    print("model self-check: FFT cross-check max relative difference "
          f"{max(v['relative_difference'] for v in sc['fft_cross_check'].values()):.2e}"
          ", analytic step response max relative difference "
          f"{max(v['relative_difference'] for v in sc['step_response'].values()):.1e}")

    # ---- 1-2. measured ---------------------------------------------------
    traces, meas_spec, floor_spec = {}, {}, None
    res["measured"] = {}
    res["meter_noise_floor"] = {}
    res["read_skew_control"] = {}
    for run, path in RUNS.items():
        tr_ = PowerTrace.load(path)
        traces[run] = tr_
        nf = meter_noise_floor(tr_)
        if nf:
            res["meter_noise_floor"][run] = nf
        for tag in sorted(tr_.windows):
            w = tr_.window(tag)
            if len(w.t) < 400:
                continue
            key = f"{run}/{tag}"
            summary, spec = measured_window(tr_, tag)
            res["measured"][key] = summary
            meas_spec[key] = spec
            res["read_skew_control"][key] = read_skew_control(tr_, tag)
            print(f"{key:26s} mean {summary['mean_w_per_gpu']:6.1f} W  "
                  f"static MAD {summary['static_offset_mad_w']:5.2f} W  "
                  f"AC diff rms {summary['ac_differential_rms_w']:6.2f} W  "
                  f"max |dev| {summary['abs_dev_max_w']:6.1f} W  "
                  f"f90 {summary['band_f90_hz']:.2f} Hz  "
                  f"var_dif/var_cm {summary['differential_var_over_common_var']:.4f}")

    # meter noise floor spectrum, for the figure
    tr0 = traces["dsv4pro_tp8"]
    cm0 = tr0.stack_mean()
    m = cm0 < IDLE_THRESHOLD_W
    d = np.diff(np.concatenate([[0], m.view(np.int8), [0]]))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    k = int(np.argmax(e - s))
    seg = tr0.between(tr0.t[s[k]], tr0.t[e[k] - 1])
    dv, _ = tx.differential(seg.power)
    ff, pp = tx.differential_spectrum(dv - dv.mean(axis=0),
                                      1 / float(np.median(np.diff(seg.t))), 512)
    floor_spec = {"f": ff, "psd": pp}

    # ---- 3. kernel reconstruction ---------------------------------------
    kern_spec, val = {}, {}
    res["kernel_reconstruction"] = {}
    res["reconstruction_validation"] = {}
    di_cases = {}
    if not args.skip_kernels:
        prices, idle, pmeta = tx.load_prices(args.fit)
        pricesU, idleU, pmetaU = tx.load_prices(args.fit_uncapped)
        res["price_list"] = {"capped": {k: round(v, 1) for k, v in prices.items()},
                             "idle_w": [round(x, 1) for x in idle],
                             "meta": pmeta,
                             "uncapped": {k: round(v, 1) for k, v in pricesU.items()}}
        for run, tag in KERNEL_WINDOWS:
            key = f"{run}/{tag}"
            print(f"binning {key} at {args.bin_ms} ms ...", flush=True)
            rec = tx.reconstruct(RUNS[run], tag, prices, idle, args.bin_ms,
                                 cache_dir=args.cache)
            summary, (f, psd, dev) = kernel_spectrum(rec)
            res["kernel_reconstruction"][key] = summary
            kern_spec[key] = {"f": f, "psd": psd}
            val[key] = validate(rec, traces[run])
            res["reconstruction_validation"][key] = val[key]
            di_cases[key] = (tx.to_current(dev), args.bin_ms / 1e3)
            v = val[key]
            print(f"  total power: MAE {v['total_power']['mae_w']:5.2f} W, "
                  f"r {v['total_power']['mean_r']:.3f}, "
                  f"energy {v['total_power']['energy_ratio']:.3f} | "
                  f"differential rms {v['differential']['reconstructed_ac_rms_w']:.2f} "
                  f"vs measured {v['differential']['measured_ac_rms_w']:.2f} W "
                  f"(ratio {v['differential']['rms_ratio']:.3f})")

            # uncapped, as the loose upper bound on the fast differential
            recU = tx.reconstruct(RUNS[run], tag, pricesU, idleU, args.bin_ms,
                                  cache_dir=args.cache)
            sU, _ = kernel_spectrum(recU)
            res["kernel_reconstruction"][key + " (uncapped prices)"] = sU

    # ---- worst case below the bin scale ---------------------------------
    res["desync"] = {}
    desync = {}
    if not args.skip_kernels and not args.skip_subms:
        prices, idle, _ = tx.load_prices(args.fit)
        for run, tag in SUBMS_WINDOWS:
            key = f"{run}/{tag}"
            print(f"sub-ms pass {key} at {args.subms_bin_ms} ms ...", flush=True)
            d, rec = desync_study(RUNS[run], tag, prices, idle,
                                  args.subms_bin_ms, args.cache)
            res["desync"][key] = d
            desync[key] = d
            sub_summary, (fsub, psub, dev) = kernel_spectrum(rec)
            res["kernel_reconstruction"][key + f" @{args.subms_bin_ms} ms"] = \
                sub_summary
            kern_spec[key + f" @{args.subms_bin_ms} ms"] = {"f": fsub, "psd": psub}
            di_cases[key + f" @{args.subms_bin_ms} ms"] = (
                tx.to_current(dev), args.subms_bin_ms / 1e3)
            print(f"  desync duty {d['desync_duty']:.3f}, run median "
                  f"{d['desync_run_ms']['median']} ms p99 {d['desync_run_ms']['p99']} ms, "
                  f"max |dev| {d['abs_dev_max_w']:.0f} W")

    cases = {}
    worst_meas = max(res["measured"], key=lambda k: res["measured"][k]["abs_dev_max_w"])
    for mk in [worst_meas, "dsv4pro_tp8/q90"]:
        if mk in cases:
            continue
        run, tag = mk.split("/")
        w = traces[run].window(tag)
        dev_m, _ = tx.differential(w.power)
        cases[f"measured 20 Hz\n{mk}"] = (tx.to_current(dev_m),
                                          float(np.median(np.diff(w.t))))
    for k in ["dsv4pro_tp8/prefill", "dsv4pro_tp8/decode"]:
        if k in di_cases:
            cases[f"kernel {args.bin_ms:g} ms\n{k}"] = di_cases[k]
        sub = k + f" @{args.subms_bin_ms} ms"
        if sub in di_cases:
            cases[f"kernel {args.subms_bin_ms:g} ms\n{k}"] = di_cases[sub]

    res["sizing"] = {}
    res["rating"] = {}
    size_cases, rating_cases = {}, {}
    for label, (di, dt) in cases.items():
        print(f"sizing: {label.replace(chr(10), ' ')} "
              f"({di.shape[0]} samples, dt {dt*1e3:g} ms) ...", flush=True)
        s = sizing(di, dt, label)
        res["sizing"][label.replace("\n", " ")] = s
        size_cases[label] = s
        r = rating_study(di, dt, label, s)
        res["rating"][label.replace("\n", " ")] = r
        rating_cases[label] = r
        d = s["differential_w"]
        print(f"   differential W: rms {d['rms']:.1f}  p99 {d['p99']:.0f}  "
              f"p99.9 {d['p99p9']:.0f}  max {d['max']:.0f}   "
              f"(balancer rated {s['balancer_rating_w']:.0f} W for the map)")
        print(f"   target Z at 5 %: "
              + "  ".join(f"{q} {v} µΩ" for q, v in
                          s["target_impedance_uohm"]["5 % of 0.85 V"].items()))
        print(f"   required f_bw*C: "
              + "  ".join(f"{gb.split(' of')[0]} {v:g} F·Hz"
                          for gb, v in s["required_f_bw_times_c_f_hz"].items()))
        for gb in GUARDBANDS:
            row = s["min_c_at_hardware_bandwidths_f"][gb]
            txt = "  ".join(f"{k.split(' (')[0].split(', ')[-1]}: {v*1e6:.3g} µF"
                            for k, v in row.items())
            print(f"     min C, {gb:26s} {txt}")

    c_ref = max(PHILLIPS_DUT2_QUADRANT_F / PHILLIPS_DUT2_A,
                STILLWELL_NODE_F / STILLWELL_NODE_A) * (300.0 / tx.V_DOMAIN)
    res["operating_points"] = {}
    for label, s in size_cases.items():
        rows = {}
        for bw_name, fb in BW_BRACKET_HZ.items():
            c = s["min_c_at_hardware_bandwidths_f"]["5 % of 0.85 V"][bw_name]
            rows[bw_name] = {
                "f_bw_hz": fb,
                "balancer_rating_w": round(s["differential_w"]["max"], 0),
                "c_node_uf": round(c * 1e6, 1),
                "c_vs_board_anchor": round(c / c_ref, 3),
                "board_plausible": bool(c <= c_ref),
                "standing_loss_w_per_gpu_hysteretic": [
                    round(s["differential_w"]["max"] * lo, 2),
                    round(s["differential_w"]["max"] * hi, 2)]
                if (lo := STANDING_LOSS_FRACTION["hysteretic light-load control"][0])
                and (hi := STANDING_LOSS_FRACTION["hysteretic light-load control"][1])
                else None,
            }
        res["operating_points"][label.replace("\n", " ")] = {
            "guardband": "5 % of 0.85 V (42.5 mV)",
            "board_capacitance_anchor_f": c_ref,
            "by_bandwidth": rows,
        }

    i_domain = 300.0 / tx.V_DOMAIN
    res["hardware_anchors"] = {
        "capacitance": {
            "Phillips 2025 DUT2 server board, 80 A quadrant": {
                "source": "[HW]",
                "c_f": PHILLIPS_DUT2_QUADRANT_F,
                "uf_per_amp": round(PHILLIPS_DUT2_QUADRANT_F / PHILLIPS_DUT2_A * 1e6, 1),
                "scaled_to_353a_h200_domain_f": round(
                    PHILLIPS_DUT2_QUADRANT_F / PHILLIPS_DUT2_A * i_domain, 6),
                "note": "8 x 1000 uF + 27 x 330 uF + 40 x 47 uF + 238 x 4.7 uF; a "
                        "conventional rail, not a stacked node",
            },
            "Stillwell 2020 stacked node, 5 V / 600 mA": {
                "source": "Table II [HW]",
                "c_f": STILLWELL_NODE_F,
                "uf_per_amp": round(STILLWELL_NODE_F / STILLWELL_NODE_A * 1e6, 1),
                "scaled_to_353a_h200_domain_f": round(
                    STILLWELL_NODE_F / STILLWELL_NODE_A * i_domain, 6),
                "note": "the closer analogue: output capacitance on a node of a "
                        "four-high series stack served by a resonant SC DPP balancer",
            },
            "Tong 2016 on-chip 4-way stack": {
                "source": "[HW]",
                "c_f": 4.5e-9,
                "note": "4.5 nF of on-die flying capacitance and explicitly NO "
                        "external inter-rail capacitance; an on-die balancer fast "
                        "enough (1.5 ns loop delay, 250 MHz x 10 phases) not to need "
                        "any, which is the opposite corner of the same trade",
            },
        },
        "balancer_bandwidth_bracket_hz": {
            "values": BW_BRACKET_HZ,
            "note": "no crossover frequency is published for any stack balancer "
                    "these are f_sw/5 from measured switching "
                    "frequencies, so they are a bracket and not a measurement",
        },
        "reference_transients": REFERENCE_TRANSIENTS,
        "standing_loss_fraction_of_rating": STANDING_LOSS_FRACTION,
        "guardband_consequence_outside_the_contour": {
            "source": "[HW], Tong 2016 Fig. 14",
            "note": "a lower-bound-only balancer converts residual imbalance into a "
                    "global clock guardband: measured 4-way stack running an "
                    "unbalanced workload was capped at 215 MHz of 250 MHz by "
                    "worst-case droop, recovered by per-layer adaptive clocking. "
                    "Missing the sizing contour costs frequency, not function.",
        },
    }

    (out / "transient_study.json").write_text(json.dumps(res, indent=1))
    print(f"\nwrote {out/'transient_study.json'}")

    figures(out, meas_spec, kern_spec, val, size_cases, rating_cases, desync,
            floor_spec)
    print(f"wrote figures in {out}")


if __name__ == "__main__":
    main()
