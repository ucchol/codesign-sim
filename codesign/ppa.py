"""First order power, performance, area and cost model of an accelerator package.

A design is (compute TFLOPs, SRAM MB, HBM stacks, scale-up GB/s). The model turns
it into silicon area, a board power envelope, an operating power at any achieved
FLOP and byte rate, a manufacturing cost and an ``Accelerator`` for the
performance model.

Calibration. Every coefficient except the compute area density and the energy
per FLOP has a documented prior (nominal, low, high) in ``PRIORS``. Those two are
then solved so that an H100 like design reproduces the H100 SXM die area
(814 mm^2) and board power (700 W). ``experiments/sensitivity.py`` samples the
priors to test which co-design conclusions survive the uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hardware import Accelerator

# name: (nominal, low, high, unit / meaning)
PRIORS = {
    "sram_mm2_per_mb": (1.0, 0.5, 1.5, "SRAM macro + tags + crossbar, mm^2 per MB, N4 class"),
    "hbm_phy_mm2": (12.0, 8.0, 16.0, "HBM PHY + controller area per stack, mm^2"),
    "link_mm2_per_gbps": (0.12, 0.06, 0.20, "SerDes area per GB/s per direction, mm^2"),
    "uncore_mm2": (80.0, 50.0, 120.0, "PCIe, media, misc IO, mm^2"),
    "hbm_pj_per_bit": (3.5, 2.5, 5.0, "HBM3/3e access energy incl. PHY, pJ/bit"),
    "link_pj_per_bit": (5.0, 3.0, 8.0, "SerDes energy, pJ/bit"),
    "sram_pj_per_bit": (0.15, 0.08, 0.3, "large SRAM read energy, pJ/bit"),
    "static_w_per_mm2": (0.08, 0.05, 0.12, "leakage + clock + idle uncore, W/mm^2"),
    "wafer_usd": (17000.0, 12000.0, 25000.0, "300 mm N4 class wafer"),
    "d0_per_cm2": (0.10, 0.07, 0.15, "defect density, negative binomial alpha=3"),
    "hbm_usd_per_stack": (360.0, 200.0, 600.0, "24 GB HBM3e stack"),
    "package_usd_per_mm2": (1.0, 0.6, 1.6, "2.5D interposer packaging per mm^2 of silicon"),
    "system_usd": (10000.0, 5000.0, 20000.0, "server, network and rack share per accelerator"),
    "usd_per_kwh": (0.08, 0.05, 0.12, "electricity"),
    "pue": (1.25, 1.1, 1.5, "facility overhead"),
    "lifetime_years": (4.0, 3.0, 5.0, "depreciation horizon"),
}

HBM_STACK_GB = 24.0          # HBM3e 8-high
HBM_STACK_TBPS = 1.0         # HBM3e per stack (B200: 8 stacks, 8 TB/s)
SRAM_TBPS_PER_MB = 0.11      # on chip bandwidth grows with banks (H100 L2: 50 MB ~ 5.5 TB/s)
RETICLE_MM2 = 830.0          # practical single die limit
MAX_DIES = 2                 # up to two reticle dies on one package (B200 style)
D2D_MM2_PER_DIE = 30.0       # die to die interface per die when split
MAX_POWER_W = 1200.0

# H100 SXM reference used for calibration.
H100_REF = dict(tflops=989.4, sram_mb=50.0, hbm_phys=6, hbm_tbps=3.35, link_gbps=450.0,
                area_mm2=814.0, tdp_w=700.0)


@dataclass
class PPAParams:
    values: dict = field(default_factory=lambda: {k: v[0] for k, v in PRIORS.items()})
    tflops_per_mm2: float = 0.0
    pj_per_flop: float = 0.0

    def __post_init__(self):
        self.calibrate()

    def __getitem__(self, k):
        return self.values[k]

    def calibrate(self):
        """Solve compute density and FLOP energy so the H100 reference is reproduced."""
        v, r = self.values, H100_REF
        other = (r["sram_mb"] * v["sram_mm2_per_mb"] + r["hbm_phys"] * v["hbm_phy_mm2"]
                 + r["link_gbps"] * v["link_mm2_per_gbps"] + v["uncore_mm2"])
        compute_area = r["area_mm2"] - other
        if compute_area <= 0:
            raise ValueError("priors leave no area for compute on the reference die")
        self.tflops_per_mm2 = r["tflops"] / compute_area
        p_hbm = r["hbm_tbps"] * 1e12 * 8 * v["hbm_pj_per_bit"] * 1e-12
        p_link = 2 * r["link_gbps"] * 1e9 * 8 * v["link_pj_per_bit"] * 1e-12
        p_static = r["area_mm2"] * v["static_w_per_mm2"]
        p_compute = r["tdp_w"] - p_hbm - p_link - p_static
        if p_compute <= 0:
            raise ValueError("priors leave no power for compute on the reference die")
        self.pj_per_flop = p_compute / (r["tflops"] * 1e12) * 1e12

    @classmethod
    def sample(cls, rng: np.random.Generator):
        """Draw each prior independently, log uniform between its low and high bounds."""
        vals = {}
        for k, (nom, lo, hi, _) in PRIORS.items():
            vals[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        return cls(values=vals)


def _f(x):
    return np.asarray(x, dtype=float)


def evaluate(tflops, sram_mb, hbm_stacks, link_gbps, params: PPAParams | None = None,
             hbm_tbps=None) -> dict:
    """Area, envelope power, cost and feasibility of design points (all arrays broadcast).

    ``hbm_stacks`` sets PHY area and HBM cost. Bandwidth defaults to HBM3e per stack and
    can be overridden (the H100 reference has 6 PHYs but 3.35 TB/s of HBM3).
    """
    P = params or PPAParams()
    v = P.values
    F, S, H, Lk = _f(tflops), _f(sram_mb), _f(hbm_stacks), _f(link_gbps)
    area_core = (F / P.tflops_per_mm2 + S * v["sram_mm2_per_mb"] + H * v["hbm_phy_mm2"]
                 + Lk * v["link_mm2_per_gbps"] + v["uncore_mm2"])
    n_dies = np.ceil(area_core / RETICLE_MM2)
    area = area_core + np.where(n_dies > 1, n_dies * D2D_MM2_PER_DIE, 0.0)
    n_dies = np.ceil(area / RETICLE_MM2)
    die_area = area / n_dies
    hbm_tbps = H * HBM_STACK_TBPS if hbm_tbps is None else _f(hbm_tbps)
    p_compute = F * 1e12 * P.pj_per_flop * 1e-12
    p_hbm = hbm_tbps * 1e12 * 8 * v["hbm_pj_per_bit"] * 1e-12
    p_link = 2 * Lk * 1e9 * 8 * v["link_pj_per_bit"] * 1e-12
    p_static = area * v["static_w_per_mm2"]
    tdp = p_compute + p_hbm + p_link + p_static
    # Manufacturing cost: dies per wafer, negative binomial yield.
    wafer_area = np.pi * 150.0 ** 2
    dpw = wafer_area / die_area - np.pi * 300.0 / np.sqrt(2 * die_area)
    yld = (1 + die_area / 100.0 * v["d0_per_cm2"] / 3.0) ** -3.0
    die_cost = v["wafer_usd"] / (dpw * yld)
    capex = (n_dies * die_cost + H * v["hbm_usd_per_stack"]
             + area * v["package_usd_per_mm2"] + v["system_usd"])
    feasible = (n_dies <= MAX_DIES) & (tdp <= MAX_POWER_W)
    return {
        "area_mm2": area, "n_dies": n_dies, "die_area_mm2": die_area, "tdp_w": tdp,
        "power_breakdown": {"compute": p_compute, "hbm": p_hbm, "link": p_link, "static": p_static},
        "die_cost_usd": die_cost, "yield": yld, "capex_usd": capex, "feasible": feasible,
        "hbm_tbps": hbm_tbps, "hbm_gb": H * HBM_STACK_GB,
    }


def operating_power(design: dict, flops_rate, hbm_rate, link_rate=0.0, params: PPAParams | None = None):
    """Average power at an achieved FLOP rate and HBM byte rate (both per device)."""
    P = params or PPAParams()
    v = P.values
    p = (design["power_breakdown"]["static"]
         + _f(flops_rate) * P.pj_per_flop * 1e-12
         + _f(hbm_rate) * 8 * v["hbm_pj_per_bit"] * 1e-12
         + _f(link_rate) * 8 * v["link_pj_per_bit"] * 1e-12)
    return np.minimum(p, design["tdp_w"])


def tco_usd_per_hour(design: dict, power_w, params: PPAParams | None = None):
    P = params or PPAParams()
    v = P.values
    hours = v["lifetime_years"] * 365 * 24
    return design["capex_usd"] / hours + _f(power_w) / 1000.0 * v["pue"] * v["usd_per_kwh"]


def to_accelerator(tflops, sram_mb, hbm_stacks, link_gbps, name="design", **overrides) -> Accelerator:
    F, S, H, Lk = _f(tflops), _f(sram_mb), _f(hbm_stacks), _f(link_gbps)
    kw = dict(name=name, peak_tflops=F, fp8_speedup=2.0, hbm_gb=H * HBM_STACK_GB,
              hbm_tbps=H * HBM_STACK_TBPS, sram_mb=S, sram_tbps=S * SRAM_TBPS_PER_MB,
              scaleup_gbps=Lk, scaleup_domain=8, scaleout_gbps=50.0, tdp_w=700.0)
    kw.update(overrides)
    return Accelerator(**kw)
