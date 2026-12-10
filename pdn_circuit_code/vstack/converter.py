"""Physical three-term converter loss model (replaces interpolated eta curves)."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class ThreeTermLoss:
    """Fixed + commutation + conduction loss model for one conversion stage."""

    name: str
    p_rated: float        # W, rated output power of the stage
    v_out: float          # V, nominal output voltage (sets R_eff)
    a_fixed: float        # loss / p_rated, load-independent
    b_switch: float       # loss / p_rated per unit load fraction
    c_cond: float         # loss / p_rated per unit load fraction^2
    provenance: str = ""
    flag: str = "[ASSERT]"

    @property
    def r_eff_ohm(self) -> float:
        """Effective series resistance implied by the conduction term."""
        return self.c_cond * self.v_out**2 / self.p_rated

    @property
    def p_fixed_w(self) -> float:
        return self.a_fixed * self.p_rated

    def loss_w(self, p_out):
        """Loss (W) delivering p_out (W). Vectorised."""
        x = np.asarray(p_out, float) / self.p_rated
        return self.p_rated * (self.a_fixed + self.b_switch * x
                               + self.c_cond * x * x)

    def eta(self, p_out):
        """Efficiency delivering p_out (W). Zero output -> zero efficiency."""
        p_out = np.asarray(p_out, float)
        p_in = p_out + self.loss_w(p_out)
        return np.divide(p_out, p_in, out=np.zeros_like(p_out),
                         where=p_in > 0)

    def eta_at_load(self, x):
        """Efficiency at load fraction x (of p_rated)."""
        return self.eta(np.asarray(x, float) * self.p_rated)

    def rescaled(self, p_rated: float, v_out: float | None = None) -> "ThreeTermLoss":
        """Same normalised loss shape at a different rating."""
        return replace(self, p_rated=p_rated,
                       v_out=self.v_out if v_out is None else v_out)


def fit_three_term(load_frac, eta, name: str, p_rated: float, v_out: float,
                   weights=None, terms=("fixed", "switch", "cond"),
                   provenance: str = "", flag: str = "[ASSERT]") -> tuple:
    """Least-squares fit of (a, b, c) to an efficiency-vs-load curve."""
    x = np.asarray(load_frac, float)
    e = np.asarray(eta, float)
    y = 1.0 / e - 1.0                     # loss as a fraction of output power
    w = np.ones_like(x) if weights is None else np.asarray(weights, float)
    cols = {"fixed": 1.0 / x, "switch": np.ones_like(x), "cond": x}
    active = list(terms)
    while active:
        A = np.stack([cols[t] for t in active], axis=1)
        sw = np.sqrt(w)[:, None]
        coef, *_ = np.linalg.lstsq(A * sw, y * np.sqrt(w), rcond=None)
        if (coef >= 0).all():
            break
        active.pop(int(np.argmin(coef)))
    c = dict(zip(active, coef))
    model = ThreeTermLoss(name=name, p_rated=p_rated, v_out=v_out,
                          a_fixed=float(c.get("fixed", 0.0)),
                          b_switch=float(c.get("switch", 0.0)),
                          c_cond=float(c.get("cond", 0.0)),
                          provenance=provenance, flag=flag)
    pred = model.eta_at_load(x)
    diag = {
        "terms_kept": active,
        "max_abs_eta_error_pp": float(np.abs(pred - e).max() * 100),
        "rms_eta_error_pp": float(np.sqrt(((pred - e) ** 2).mean()) * 100),
        "fit_points": [{"load": float(xi), "eta_source": float(ei),
                        "eta_model": float(pi)}
                       for xi, ei, pi in zip(x, e, pred)],
    }
    return model, diag


ZHU2024_LOAD = (0.03, 0.07, 0.10, 0.13, 0.20, 0.26, 0.33, 0.50, 0.67, 0.87, 1.00)
ZHU2024_ETA = (0.825, 0.88, 0.905, 0.913, 0.924, 0.927, 0.924, 0.911, 0.894,
               0.873, 0.857)
ZHU2024_W = (1, 1, 1, 1, 1, 4, 1, 1, 1, 4, 4)
ZHU2024_P_RATED = 1500.0    # 1500 A at 1 V (Table IV)
ZHU2024_V_OUT = 1.0

TWOSTAGE_LOAD = (0.10, 0.30, 0.50, 0.80, 1.00)
TWOSTAGE_ETA = (0.87, 0.91, 0.91, 0.90, 0.88)

DPM_LOAD = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00)
DPM_ETA = (0.646, 0.768, 0.816, 0.841, 0.861, 0.867, 0.836)
DPM_P_RATED = 1000.0        # 1 kW at 1 V (Sec. II)

CASRES_LOAD = (10 / 60, 20 / 60, 30 / 60, 40 / 60, 50 / 60, 1.0)
CASRES_ETA = (0.990, 0.988, 0.985, 0.981, 0.977, 0.972)
CASRES_P_RATED = 720.0
BUCK4_LOAD = (5 / 60, 40 / 60, 1.0)
BUCK4_ETA = (0.880, 0.960, 0.958)
BUCK4_P_RATED = 720.0

FRONT_END_V_OUT = 12.0      # the measured 4:1 stages are 48 -> 12 V


def _build():
    conv, front = {}, {}
    conv["zhu2024_direct"], _ = fit_three_term(
        ZHU2024_LOAD, ZHU2024_ETA, "zhu2024_direct", ZHU2024_P_RATED,
        ZHU2024_V_OUT, weights=ZHU2024_W,
        provenance="Zhu 2024 Fig. 17 system-efficiency curve, caption anchors "
                   "weighted 4x; cross-checked against the Fig. 19 loss "
                   "breakdown",
        flag="[HW]")
    conv["two_stage_commercial"], _ = fit_three_term(
        TWOSTAGE_LOAD, TWOSTAGE_ETA, "two_stage_commercial", 1000.0, 1.0,
        provenance="Zhu 2024 Table VI + Liu & Tan 2023 composite curve",
        flag="[HW, composite]")
    conv["dpm_lightload_pwm"], _ = fit_three_term(
        DPM_LOAD, DPM_ETA, "dpm_lightload_pwm", DPM_P_RATED, 1.0,
        provenance="Krishnakumar & Partin-Vaisband 2026 Fig. 2a bar labels",
        flag="[SIM]")
    front["casres_sc_4to1"], _ = fit_three_term(
        CASRES_LOAD, CASRES_ETA, "casres_sc_4to1", CASRES_P_RATED,
        FRONT_END_V_OUT,
        provenance="Liu & Tan 2023 Fig. 19 cascaded resonant SC, 48->12 V",
        flag="[HW via review]")
    front["buck_4to1"], _ = fit_three_term(
        BUCK4_LOAD, BUCK4_ETA, "buck_4to1", BUCK4_P_RATED, FRONT_END_V_OUT,
        provenance="Liu & Tan 2023 EPC9130 multiphase buck, 48->12 V",
        flag="[HW via review]")
    return conv, front


CONVENTIONAL_MODELS, FRONT_END_MODELS = _build()


ZHU_FIG19 = {
    395: {"eta": 0.927, "shares": {
        "mosfet_switching": 23.1, "gate_drive": 17.8, "mosfet_conduction": 13.4,
        "pcb_trace": 11.4, "body_diode": 10.6, "inductor_core": 7.3,
        "parasitic_inductance": 7.0, "flying_cap_esr": 3.3,
        "inductor_winding": 2.2, "misc": 3.9}},
    1500: {"eta": 0.857, "shares": {
        "mosfet_conduction": 32.7, "pcb_trace": 22.7, "mosfet_switching": 9.5,
        "body_diode": 9.2, "parasitic_inductance": 7.0, "flying_cap_esr": 6.7,
        "inductor_winding": 4.2, "gate_drive": 2.3, "inductor_core": 0.9,
        "misc": 4.8}},
}
TERM_OF_MECHANISM = {
    "gate_drive": "fixed", "inductor_core": "fixed",
    "mosfet_switching": "switch", "body_diode": "switch",
    "parasitic_inductance": "switch",
    "mosfet_conduction": "cond", "pcb_trace": "cond",
    "flying_cap_esr": "cond", "inductor_winding": "cond",
    "misc": "misc",
}


def zhu_fig19_decomposition(v_out: float = ZHU2024_V_OUT,
                            i_rated: float = 1500.0) -> dict:
    """Per-term loss estimates from the measured loss breakdown, per operating point."""
    out = {}
    for i_out, d in ZHU_FIG19.items():
        p_out = v_out * i_out
        loss = p_out * (1.0 / d["eta"] - 1.0)
        terms = {"fixed": 0.0, "switch": 0.0, "cond": 0.0, "misc": 0.0}
        for mech, share in d["shares"].items():
            terms[TERM_OF_MECHANISM[mech]] += share / 100.0 * loss
        out[i_out] = {
            "load_fraction": i_out / i_rated,
            "p_out_w": p_out,
            "total_loss_w": loss,
            "fixed_w": terms["fixed"],
            "switch_w": terms["switch"],
            "switch_v_per_a": terms["switch"] / i_out,
            "cond_w": terms["cond"],
            "cond_r_eff_ohm": terms["cond"] / i_out**2,
            "misc_w": terms["misc"],
            "a_equiv": terms["fixed"] / (v_out * i_rated),
            "b_equiv": terms["switch"] / (v_out * i_rated) / (i_out / i_rated),
            "c_equiv": terms["cond"] / (v_out * i_rated) / (i_out / i_rated)**2,
        }
    return out


RATIO_SCALINGS = {
    # limit, device assumption -> R_out * (dimensionless) as a function of n
    ("FSL", "optimal"): lambda n: 32.0 * (n - 1) ** 2,
    ("FSL", "single"): lambda n: 8.0 * (3 * n - 2) ** 2,
    ("SSL", "optimal"): lambda n: (n**2 - 2) ** 2 / 8.0,
    ("SSL", "single"): lambda n: n**4 / 4.0,
}


def conduction_ratio_multiplier(n_from: float, n_to: float,
                                limit: str = "FSL",
                                devices: str = "optimal") -> float:
    """Conduction-loss multiplier for rebuilding an n_from:1 stage as n_to:1."""
    r = RATIO_SCALINGS[(limit, devices)]
    return (r(n_to) / n_to**2) / (r(n_from) / n_from**2)


def scale_conversion_ratio(model: ThreeTermLoss, n_from: float, n_to: float,
                           limit: str = "FSL", devices: str = "optimal",
                           name: str | None = None) -> ThreeTermLoss:
    """Project a measured n_from:1 stage onto an n_to:1 stage."""
    m = conduction_ratio_multiplier(n_from, n_to, limit, devices)
    return replace(model, c_cond=model.c_cond * m,
                   name=name or f"{model.name}_to_{n_to:g}to1_{limit}_{devices}",
                   provenance=f"{model.provenance}; conduction term x{m:.3f} "
                              f"for {n_from:g}:1 -> {n_to:g}:1 via Seeman 2006 "
                              f"{limit} ({devices}-voltage devices)",
                   flag="[HW base, FW ratio scaling, ASSERT fixed/commutation]")


def front_end_candidates(n_stack: int = 8, v_core: float = 0.85,
                         p_rated: float = 4800.0) -> dict:
    """Candidate 48 V -> N*v_core front-end models, all projected from 4:1 hardware."""
    n_to = 48.0 / (n_stack * v_core)
    v_out = n_stack * v_core
    out = {}
    for base_name, base in FRONT_END_MODELS.items():
        for limit in ("FSL", "SSL"):
            for devices in ("optimal", "single"):
                m = scale_conversion_ratio(base, 4.0, n_to, limit, devices,
                                           name=f"{base_name}_{limit}_{devices}")
                out[m.name] = m.rescaled(p_rated, v_out)
    return out


MAZUMDAR_IMBALANCE = (0.0, 0.25, 0.50, 0.75, 1.00)
MAZUMDAR_ETA_SYS = (0.9504, 0.9046, 0.8730, 0.8656, 0.8057)
MAZUMDAR_V_DOMAIN = 0.6       # V, 1.2 V -> 0.6 V 2:1 conversion (p. 257)
MAZUMDAR_I_MAX = 0.200        # A, I_Load(max) (Fig. 6 caption)
MAZUMDAR_P_RATED = MAZUMDAR_V_DOMAIN * MAZUMDAR_I_MAX   # 0.12 W shuttled at x=1


def balancer_loss_fraction(imbalance, eta_sys):
    """Balancer loss / P_rated_bal from a two-domain stacked-system efficiency."""
    x = np.asarray(imbalance, float)
    return (2.0 - x) * (1.0 / np.asarray(eta_sys, float) - 1.0)


def balancer_system_eta(imbalance, loss_fraction):
    """Inverse of balancer_loss_fraction -- back to the published y-axis."""
    x = np.asarray(imbalance, float)
    return (2.0 - x) / ((2.0 - x) + np.asarray(loss_fraction, float))


@dataclass(frozen=True)
class BalancerCurve:
    """Interpolated balancer loss vs shuttled power."""

    name: str
    p_rated: float                 # W, shuttled power at 100 % imbalance
    load_frac: tuple
    loss_frac: tuple
    provenance: str = ""
    flag: str = "[ASSERT]"

    @property
    def a_fixed(self) -> float:
        """Loss fraction at zero shuttled power (quiescent + residual switching)."""
        return float(self.loss_frac[0])

    @property
    def p_fixed_w(self) -> float:
        return self.a_fixed * self.p_rated

    def loss_frac_at(self, x):
        """Loss / p_rated at load fraction x. Vectorised."""
        x = np.asarray(x, float)
        lf = np.asarray(self.load_frac, float)
        yf = np.asarray(self.loss_frac, float)
        y = np.interp(x, lf, yf)
        slope = (yf[-1] - yf[-2]) / (lf[-1] - lf[-2])
        return np.where(x > lf[-1], yf[-1] + slope * (x - lf[-1]), y)

    def loss_w(self, p_out):
        """Loss (W) shuttling p_out (W)."""
        p_out = np.asarray(p_out, float)
        return self.p_rated * self.loss_frac_at(p_out / self.p_rated)

    def eta(self, p_out):
        """Balancer conversion efficiency shuttling p_out (W)."""
        p_out = np.asarray(p_out, float)
        p_in = p_out + self.loss_w(p_out)
        return np.divide(p_out, p_in, out=np.zeros_like(p_out), where=p_in > 0)

    def eta_at_load(self, x):
        return self.eta(np.asarray(x, float) * self.p_rated)

    def system_eta_at_load(self, x):
        """The published quantity: two-domain P_logic / P_supply at imbalance x."""
        return balancer_system_eta(x, self.loss_frac_at(x))

    def rescaled(self, p_rated: float) -> "BalancerCurve":
        """Same normalised loss shape at a different rating. [ASSERT]"""
        return replace(self, p_rated=p_rated)

    def with_fixed(self, a_fixed: float, name: str | None = None,
                   flag: str | None = None) -> "BalancerCurve":
        """Same measured load dependence with the zero-imbalance term set to `a_fixed`."""
        a = self.a_fixed
        return replace(self, name=name or f"{self.name}_a{a_fixed:.3f}",
                       loss_frac=tuple(v - a + a_fixed for v in self.loss_frac),
                       provenance=f"{self.provenance}; zero-imbalance overhead "
                                  f"shifted from {a:.4f} to {a_fixed:.4f} of "
                                  f"rating, load-dependent increments unchanged",
                       flag=flag or "[SIM base, standing term overridden]")

    def without_fixed(self, name: str | None = None) -> "BalancerCurve":
        """Same curve with the zero-imbalance overhead removed."""
        a = self.a_fixed
        return replace(self, name=name or f"{self.name}_no_fixed",
                       loss_frac=tuple(v - a for v in self.loss_frac),
                       provenance=f"{self.provenance}; zero-imbalance overhead "
                                  f"({a:.4f} of rating) removed",
                       flag="[SIM base, ASSERT no-load shutdown]")


def fit_balancer(load_frac, loss_frac, name: str, p_rated: float,
                 v_out: float, terms=("fixed", "switch", "cond"),
                 provenance: str = "", flag: str = "[ASSERT]") -> tuple:
    """Least-squares fit of P_loss/P_rated = a + b*x + c*x^2 in LOSS space."""
    x = np.asarray(load_frac, float)
    y = np.asarray(loss_frac, float)
    cols = {"fixed": np.ones_like(x), "switch": x, "cond": x * x}
    active = list(terms)
    while active:
        A = np.stack([cols[t] for t in active], axis=1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        if (coef >= 0).all():
            break
        active.pop(int(np.argmin(coef)))
    c = dict(zip(active, coef))
    model = ThreeTermLoss(name=name, p_rated=p_rated, v_out=v_out,
                          a_fixed=float(c.get("fixed", 0.0)),
                          b_switch=float(c.get("switch", 0.0)),
                          c_cond=float(c.get("cond", 0.0)),
                          provenance=provenance, flag=flag)
    pred = model.loss_w(x * p_rated) / p_rated
    e_src = balancer_system_eta(x, y)
    e_fit = balancer_system_eta(x, pred)
    diag = {
        "terms_kept": active,
        "max_abs_sys_eta_error_pp": float(np.abs(e_fit - e_src).max() * 100),
        "rms_sys_eta_error_pp": float(np.sqrt(((e_fit - e_src) ** 2).mean()) * 100),
        "fit_points": [{"imbalance": float(xi), "loss_frac_source": float(yi),
                        "loss_frac_model": float(pi),
                        "sys_eta_source": float(si), "sys_eta_model": float(mi)}
                       for xi, yi, pi, si, mi in zip(x, y, pred, e_src, e_fit)],
    }
    return model, diag


MAZUMDAR_LOSS_FRAC = tuple(
    float(v) for v in balancer_loss_fraction(MAZUMDAR_IMBALANCE, MAZUMDAR_ETA_SYS))

MAZUMDAR_BALANCER = BalancerCurve(
    name="mazumdar2013_sc_balancer",
    p_rated=MAZUMDAR_P_RATED,
    load_frac=MAZUMDAR_IMBALANCE,
    loss_frac=MAZUMDAR_LOSS_FRAC,
    provenance="Mazumdar & Stan 2013 Fig. 6b (body p. 258), push-pull SC "
               "balancer with dual-boundary hysteretic control, 1.2->0.6 V, "
               "I_Load(max) 200 mA; stacked-system efficiency converted to "
               "balancer loss via P_loss = P_logic*(1/eta_sys - 1)",
    flag="[SIM]")

MAZUMDAR_BALANCER_FIT, MAZUMDAR_BALANCER_FIT_DIAG = fit_balancer(
    MAZUMDAR_IMBALANCE, MAZUMDAR_LOSS_FRAC, "mazumdar2013_sc_balancer_fit",
    MAZUMDAR_P_RATED, MAZUMDAR_V_DOMAIN,
    provenance="Constrained (fixed + linear) LS fit of the Mazumdar 2013 "
               "Fig. 6b loss curve; the I^2 term fits negative and is dropped, "
               "so this curve does not identify the conduction mechanism",
    flag="[SIM]")


def balancer_candidates(p_rated: float = 250.0) -> dict:
    """Balancer models to bracket the headline, all rated to `p_rated`."""
    return {
        "mazumdar_interp": MAZUMDAR_BALANCER.rescaled(p_rated),
        "mazumdar_fit": MAZUMDAR_BALANCER_FIT.rescaled(p_rated,
                                                       MAZUMDAR_V_DOMAIN),
        "mazumdar_interp_no_fixed":
            MAZUMDAR_BALANCER.without_fixed().rescaled(p_rated),
    }
