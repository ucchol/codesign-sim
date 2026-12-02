import numpy as np
import pytest

from codesign import ppa


def test_calibration_reproduces_h100_exactly():
    r = ppa.H100_REF
    d = ppa.evaluate(r["tflops"], r["sram_mb"], r["hbm_phys"], r["link_gbps"], hbm_tbps=r["hbm_tbps"])
    assert d["area_mm2"] == pytest.approx(r["area_mm2"], rel=1e-12)
    assert d["tdp_w"] == pytest.approx(r["tdp_w"], rel=1e-12)


@pytest.mark.parametrize("seed", range(25))
def test_calibration_holds_for_every_prior_sample(seed):
    p = ppa.PPAParams.sample(np.random.default_rng(seed))
    r = ppa.H100_REF
    d = ppa.evaluate(r["tflops"], r["sram_mb"], r["hbm_phys"], r["link_gbps"], params=p, hbm_tbps=r["hbm_tbps"])
    assert d["area_mm2"] == pytest.approx(r["area_mm2"]) and d["tdp_w"] == pytest.approx(r["tdp_w"])
    assert p.tflops_per_mm2 > 0 and p.pj_per_flop > 0


def test_monotone_area_power_and_split_into_dies():
    F = np.array([500.0, 1000, 1500, 2000, 2500])
    d = ppa.evaluate(F, 64, 6, 450)
    assert np.all(np.diff(d["area_mm2"]) > 0) and np.all(np.diff(d["tdp_w"]) > 0)
    assert d["n_dies"][0] == 1 and d["n_dies"][-1] >= 2
    assert np.all((d["yield"] > 0) & (d["yield"] <= 1))


def test_operating_power_between_static_and_tdp():
    d = ppa.evaluate(1000.0, 64, 6, 450)
    lo = ppa.operating_power(d, 0.0, 0.0)
    hi = ppa.operating_power(d, 1e18, 1e15)
    assert lo == pytest.approx(d["power_breakdown"]["static"]) and hi == pytest.approx(d["tdp_w"])
