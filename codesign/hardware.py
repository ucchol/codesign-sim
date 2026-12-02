"""Accelerator descriptions.

Every numeric field may be a Python float or a NumPy array. All performance
functions in this package are written with NumPy broadcasting, so an
``Accelerator`` whose fields are arrays of shape ``(n_designs, 1)`` evaluates a
whole design space against a whole configuration space in one call.

Peak numbers are *dense* (no structured sparsity) and come from vendor
datasheets; see ``docs/sources.md``. Fields marked "assumed" are not published
by the vendor and are modelling assumptions, documented as such.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

DTYPE_BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0, "int4": 0.5}


@dataclass(frozen=True)
class Accelerator:
    name: str
    peak_tflops: Any          # dense BF16/FP16 tensor throughput, TFLOP/s
    fp8_speedup: Any          # dense FP8 rate divided by dense BF16 rate (1.0 if no FP8 units)
    hbm_gb: Any               # device memory capacity, GB (1e9 bytes)
    hbm_tbps: Any             # peak device memory bandwidth, TB/s
    sram_mb: Any              # last level on-chip SRAM (L2 / Infinity Cache), MB
    sram_tbps: Any            # on-chip SRAM bandwidth, TB/s (assumed, see docs)
    scaleup_gbps: Any         # scale-up link bandwidth per device per direction, GB/s
    scaleup_domain: Any       # devices reachable over the scale-up fabric
    scaleout_gbps: Any        # scale-out NIC bandwidth per device per direction, GB/s
    tdp_w: Any                # board power, W
    gemm_eff: Any = 0.80      # sustained fraction of peak for large GEMMs
    mem_eff: Any = 0.85       # sustained fraction of peak HBM bandwidth
    vector_ratio: Any = 8.0   # tensor peak divided by vector (non-matrix) peak
    kernel_us: Any = 3.0      # fixed cost per kernel launch, microseconds
    link_us: Any = 0.7        # per-step latency of a collective, microseconds
    scaleout_us: Any = 5.0    # per-step latency over the scale-out network, microseconds
    overlap: Any = 1.0        # 1 = compute and memory fully overlap (pure roofline), 0 = they add
    gemm_m_half: Any = 0.0    # skinny GEMM penalty, efficiency scales by M / (M + m_half)

    # ---- convenience views in SI units -------------------------------------------------
    @property
    def flops(self):
        return np.asarray(self.peak_tflops, dtype=float) * 1e12

    @property
    def hbm_bw(self):
        return np.asarray(self.hbm_tbps, dtype=float) * 1e12

    @property
    def hbm_bytes(self):
        return np.asarray(self.hbm_gb, dtype=float) * 1e9

    @property
    def sram_bytes(self):
        return np.asarray(self.sram_mb, dtype=float) * 1e6

    @property
    def sram_bw(self):
        return np.asarray(self.sram_tbps, dtype=float) * 1e12

    @property
    def ridge_point(self):
        """Arithmetic intensity (FLOP/byte) at which the roofline bends."""
        return self.flops / self.hbm_bw

    def with_(self, **kw) -> "Accelerator":
        return replace(self, **kw)

    def scaled(self, compute=1.0, bandwidth=1.0, capacity=1.0, interconnect=1.0, sram=1.0):
        """What-if knob: scale one or more resources multiplicatively."""
        return replace(
            self,
            name=f"{self.name}*",
            peak_tflops=np.asarray(self.peak_tflops) * compute,
            hbm_tbps=np.asarray(self.hbm_tbps) * bandwidth,
            hbm_gb=np.asarray(self.hbm_gb) * capacity,
            scaleup_gbps=np.asarray(self.scaleup_gbps) * interconnect,
            sram_mb=np.asarray(self.sram_mb) * sram,
            sram_tbps=np.asarray(self.sram_tbps) * sram,
        )

    def to_dict(self) -> dict:
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            out[f.name] = v.tolist() if isinstance(v, np.ndarray) else v
        return out


# ---------------------------------------------------------------------------------------
# Presets. Dense peak numbers only. Sources are listed in docs/sources.md.
# ---------------------------------------------------------------------------------------
PRESETS: dict[str, Accelerator] = {
    "A100-SXM-80GB": Accelerator(
        name="A100-SXM-80GB", peak_tflops=312.0, fp8_speedup=1.0, hbm_gb=80, hbm_tbps=2.039,
        sram_mb=40, sram_tbps=5.0, scaleup_gbps=300, scaleup_domain=8, scaleout_gbps=25,
        tdp_w=400),
    "H100-SXM": Accelerator(
        name="H100-SXM", peak_tflops=989.4, fp8_speedup=2.0, hbm_gb=80, hbm_tbps=3.35,
        sram_mb=50, sram_tbps=5.5, scaleup_gbps=450, scaleup_domain=8, scaleout_gbps=50,
        tdp_w=700),
    "B200": Accelerator(
        name="B200", peak_tflops=2250.0, fp8_speedup=2.0, hbm_gb=180, hbm_tbps=7.75,
        sram_mb=126, sram_tbps=12.0, scaleup_gbps=900, scaleup_domain=8, scaleout_gbps=50,
        tdp_w=1000),
    "MI300X": Accelerator(
        name="MI300X", peak_tflops=1307.4, fp8_speedup=2.0, hbm_gb=192, hbm_tbps=5.3,
        sram_mb=256, sram_tbps=14.0, scaleup_gbps=448, scaleup_domain=8, scaleout_gbps=50,
        tdp_w=750),
    "L4": Accelerator(
        name="L4", peak_tflops=121.0, fp8_speedup=2.0, hbm_gb=24, hbm_tbps=0.300,
        sram_mb=48, sram_tbps=2.0, scaleup_gbps=32, scaleup_domain=1, scaleout_gbps=12.5,
        tdp_w=72),
    "T4": Accelerator(
        name="T4", peak_tflops=65.0, fp8_speedup=1.0, hbm_gb=16, hbm_tbps=0.320,
        sram_mb=4, sram_tbps=1.0, scaleup_gbps=16, scaleup_domain=1, scaleout_gbps=12.5,
        tdp_w=70),
}


def get(name: str) -> Accelerator:
    try:
        return PRESETS[name]
    except KeyError as exc:
        raise KeyError(f"unknown accelerator {name!r}; choose from {sorted(PRESETS)}") from exc


def stack(accels: list[Accelerator], axis_shape=(-1, 1)) -> Accelerator:
    """Pack several accelerators into one array-valued Accelerator for broadcasting."""
    kw = {}
    for f in fields(Accelerator):
        vals = [getattr(a, f.name) for a in accels]
        if f.name == "name":
            kw["name"] = "|".join(vals)
        else:
            kw[f.name] = np.asarray(vals, dtype=float).reshape(axis_shape)
    return Accelerator(**kw)
