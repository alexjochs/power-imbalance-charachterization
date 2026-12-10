"""Quasi-static PDN loss models: conventional per-GPU conversion vs. voltage stack."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .converter import (CONVENTIONAL_MODELS, MAZUMDAR_BALANCER, BalancerCurve,
                        ThreeTermLoss, front_end_candidates)
from .traces import PowerTrace

RHO_CU = 1.68e-8  # ohm*m, copper resistivity at ~20 C


@dataclass(frozen=True)
class SegmentR:
    """Series resistance decomposition of one GPU's core-current path (ohms)."""
    die: float = 20e-6      # ASSUMED; no published on-die grid R (gap)
    pkg: float = 10e-6      # ASSUMED; consistent with paralleled pin counts
    board: float = 15e-6    # ASSUMED, converter-output -> package run

    @property
    def total(self) -> float:
        return self.die + self.pkg + self.board


@dataclass(frozen=True)
class Baseline:
    """One candidate conventional 48 V -> core conversion baseline."""
    name: str
    eta_load: tuple
    eta_val: tuple
    p_max: float = 1000.0   # W per GPU, full-load reference for the curve
    provenance: str = "PLACEHOLDER"

    @property
    def loss_model(self) -> ThreeTermLoss | None:
        """Three-term physical model for the same stage, rated to p_max."""
        m = CONVENTIONAL_MODELS.get(self.name)
        return m.rescaled(self.p_max) if m is not None else None


BASELINES: dict[str, Baseline] = {
    b.name: b for b in (
        Baseline("zhu2024_direct",
                 (0.03, 0.07, 0.10, 0.13, 0.20, 0.26, 0.33, 0.50, 0.67, 0.87, 1.0),
                 (0.825, 0.88, 0.905, 0.913, 0.924, 0.927, 0.924, 0.911, 0.894,
                  0.873, 0.857),
                 provenance="Zhu 2024 Fig. 17 [HW]; peak 92.7 % @0.26, full 85.7 %"),
        Baseline("two_stage_commercial",
                 (0.1, 0.3, 0.5, 0.8, 1.0), (0.87, 0.91, 0.91, 0.90, 0.88),
                 provenance="Zhu 2024 Table VI + Liu & Tan 2023 [HW, composite]"),
        Baseline("dpm_lightload_pwm",
                 (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0),
                 (0.646, 0.768, 0.816, 0.841, 0.861, 0.867, 0.836),
                 provenance="Krishnakumar & Partin-Vaisband 2026 Fig. 2a [SIM]"),
        Baseline("end_to_end_pessimistic",
                 (0.1, 1.0), (0.70, 0.70),
                 provenance="Krishnakumar 2026 Fig. 14 [ASSERT]; cf. Zou 79-80 % [SIM]"),
    )
}


@dataclass(frozen=True)
class ConvParams:
    v_core: float = 0.85
    r: SegmentR = field(default_factory=SegmentR)
    baseline: Baseline = None
    use_physical: bool = False

    def __post_init__(self):
        if self.baseline is None:
            object.__setattr__(self, "baseline", BASELINES["two_stage_commercial"])


@dataclass(frozen=True)
class StackParams:
    v_core: float = 0.85
    n_stack: int = 8
    r: SegmentR = field(default_factory=SegmentR)
    link_length_ratio: float = 4.0  # inter-GPU link length / conventional board run
    r_link: float | None = None
    eta_balancer: float = 0.881
    use_physical_balancer: bool = False
    balancer_model: BalancerCurve | ThreeTermLoss | None = None
    eta_front_end: float = 0.975
    balancer_p_max: float = 250.0
    use_physical: bool = False
    front_end_model: ThreeTermLoss | None = None
    front_end_p_rated: float = 4800.0   # W, 8 x 600 W node rating

    @property
    def r_link_eff(self) -> float:
        return self.r.board * self.link_length_ratio if self.r_link is None else self.r_link

    @property
    def front_end_model_eff(self) -> ThreeTermLoss:
        if self.front_end_model is not None:
            return self.front_end_model.rescaled(self.front_end_p_rated,
                                                 self.n_stack * self.v_core)
        cands = front_end_candidates(self.n_stack, self.v_core,
                                     self.front_end_p_rated)
        return cands["casres_sc_4to1_FSL_optimal"]

    @property
    def balancer_model_eff(self):
        m = MAZUMDAR_BALANCER if self.balancer_model is None else self.balancer_model
        return (m.rescaled(self.balancer_p_max, m.v_out)
                if isinstance(m, ThreeTermLoss) else m.rescaled(self.balancer_p_max))


DEFAULT_CONV = ConvParams()
DEFAULT_STACK = StackParams()


def conventional_losses(trace: PowerTrace, p: ConvParams = DEFAULT_CONV) -> dict:
    """Per-sample losses for N independent conventional PDNs."""
    P = trace.power                       # (T, N) delivered to silicon
    i_core = P / p.v_core                 # per-GPU core current
    loss_r = i_core**2 * p.r.total        # die+pkg+board at full per-GPU current
    b = p.baseline
    p_stage = P + loss_r                  # the converter must supply both
    model = b.loss_model if p.use_physical else None
    if model is not None:
        loss_conv = model.loss_w(p_stage)
    else:
        eta = np.interp(P / b.p_max, b.eta_load, b.eta_val)
        loss_conv = p_stage * (1.0 / eta - 1.0)
    return _pack(trace, {"conversion": loss_conv, "i2r": loss_r}, P)


def stacked_losses(trace: PowerTrace, p: StackParams = DEFAULT_STACK) -> dict:
    """Per-sample losses for a series stack with lossy balancers."""
    P = trace.power                       # (T, N)
    p_mean = P.mean(axis=1)               # (T,)
    i_gpu = P / p.v_core                  # (T, N) local per-GPU current
    i_stack = p_mean / p.v_core           # (T,) shared series current
    loss_local = i_gpu**2 * (p.r.die + p.r.pkg)
    loss_link = (i_stack**2 * p.r_link_eff)[:, None] * np.ones_like(P)
    dev = P - p_mean[:, None]
    if p.use_physical_balancer:
        # One balancer per GPU, each priced at the power it actually shuttles.
        loss_bal = p.balancer_model_eff.loss_w(np.abs(dev))
    else:
        loss_bal = np.abs(dev) * (1.0 / p.eta_balancer - 1.0)
    p_in = P + loss_local + loss_link + loss_bal
    if p.use_physical:
        model = p.front_end_model_eff
        p_stage = p_in.sum(axis=1)                     # (T,)
        loss_fe = (model.loss_w(p_stage) / P.shape[1])[:, None] * np.ones_like(P)
    else:
        loss_fe = p_in * (1.0 / p.eta_front_end - 1.0)
    out = _pack(trace, {"i2r_local": loss_local, "i2r_link": loss_link,
                        "balancer": loss_bal, "front_end": loss_fe}, P)
    out["balancer_shunt_w"] = np.abs(dev)          # (T, N) sizing signal
    out["balancer_util_p99"] = float(np.percentile(np.abs(dev), 99) / p.balancer_p_max)
    out["balancer_overload_frac"] = float((np.abs(dev) > p.balancer_p_max).mean())
    out["imbalance_fraction"] = float(np.abs(dev).sum() / P.sum()) if P.sum() else 0.0
    shuttled = float(np.abs(dev).sum())
    out["eta_balancer_eff"] = (shuttled / (shuttled + float(loss_bal.sum()))
                               if shuttled else 0.0)
    f = out["imbalance_fraction"]
    out["imbalance_ratio_equiv"] = 2.0 * f / (1.0 + f)
    fe_in = p_in.sum(axis=1)
    out["eta_front_end_eff"] = float(
        fe_in.mean() / (fe_in + loss_fe.sum(axis=1)).mean())
    return out


def _pack(trace: PowerTrace, components: dict, P: np.ndarray) -> dict:
    total = sum(components.values())
    delivered = P.sum()
    return {
        "t": trace.t,
        "components": components,          # each (T, N) watts
        "loss_total_w": total.sum(axis=1),  # (T,)
        "avg_loss_w": float(total.sum(axis=1).mean()),
        "loss_fraction": float(total.sum() / delivered) if delivered else 0.0,
        "breakdown_avg_w": {k: float(v.sum(axis=1).mean()) for k, v in components.items()},
    }


def compare(trace: PowerTrace, cp: ConvParams, sp: StackParams = DEFAULT_STACK) -> dict:
    """Stack vs one conventional baseline."""
    c = conventional_losses(trace, cp)
    s = stacked_losses(trace, sp)
    return {
        "baseline": cp.baseline.name,
        "conventional": {k: c[k] for k in ("avg_loss_w", "loss_fraction", "breakdown_avg_w")},
        "stacked": {k: s[k] for k in ("avg_loss_w", "loss_fraction", "breakdown_avg_w")},
        "stacked_extra": {k: s[k] for k in
                          ("balancer_util_p99", "balancer_overload_frac", "imbalance_fraction")},
        "loss_reduction": 1.0 - s["avg_loss_w"] / c["avg_loss_w"] if c["avg_loss_w"] else 0.0,
    }


def compare_all(trace: PowerTrace, sp: StackParams = DEFAULT_STACK,
                r: SegmentR | None = None) -> dict:
    """Headline table: the stack against every candidate baseline."""
    r = r if r is not None else sp.r
    return {name: compare(trace, ConvParams(v_core=sp.v_core, r=r, baseline=b,
                                            use_physical=sp.use_physical), sp)
            for name, b in BASELINES.items()}


def crossover_r_link(trace: PowerTrace, cp: ConvParams,
                     sp: StackParams = DEFAULT_STACK,
                     r_max: float = 5e-3) -> dict:
    """Largest inter-GPU link resistance at which the stack still wins."""
    c_loss = conventional_losses(trace, cp)["avg_loss_w"]

    def stack_loss(r_link: float) -> float:
        return stacked_losses(trace, replace(sp, r_link=r_link))["avg_loss_w"]

    if stack_loss(0.0) >= c_loss:
        return {"baseline": cp.baseline.name, "r_link_crossover_ohm": 0.0,
                "note": "stack loses even with a lossless link"}
    lo, hi = 0.0, r_max
    if stack_loss(hi) < c_loss:
        return {"baseline": cp.baseline.name, "r_link_crossover_ohm": float("inf"),
                "note": f"stack still wins at r_link={r_max:g} ohm"}
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if stack_loss(mid) < c_loss else (lo, mid)
    r_star = 0.5 * (lo + hi)
    return {
        "baseline": cp.baseline.name,
        "r_link_crossover_ohm": r_star,
        "copper_mm2_at_length": {f"{l_cm} cm": busbar_area_mm2(r_star, l_cm / 100.0)
                                 for l_cm in (5, 10, 20)},
    }


def busbar_area_mm2(r_ohm: float, length_m: float) -> float:
    """Copper cross-section (mm^2) for a run of `length_m` at resistance `r_ohm`."""
    return RHO_CU * length_m / r_ohm * 1e6 if r_ohm > 0 else float("inf")
