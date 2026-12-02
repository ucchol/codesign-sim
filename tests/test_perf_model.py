"""Properties of the performance model and broadcasting correctness.

Vectorised evaluation is what makes design space search fast, so every vectorised
result is checked against a plain Python loop of scalar calls.
"""
import numpy as np
import pytest

from codesign import dlrm, inference, training
from codesign.hardware import PRESETS, get, stack
from codesign.models import DLRMS, TRANSFORMERS
from codesign.ops import Op, op_time

RNG = np.random.default_rng(7)


def test_op_time_is_bounded_by_roofline():
    hw = get("H100-SXM")
    for _ in range(200):
        fl, wb, io = RNG.uniform(1e6, 1e13), RNG.uniform(0, 1e9), RNG.uniform(0, 1e9)
        t, _, _ = op_time(Op("x", "gemm", flops=fl, w_bytes=wb, io_bytes=io), hw)
        assert t >= fl / (hw.flops * hw.gemm_eff) - 1e-15
        assert t >= (wb + io) / (hw.hbm_bw * hw.mem_eff) - 1e-15


@pytest.mark.parametrize("knob", ["compute", "bandwidth", "interconnect", "sram"])
def test_more_resources_never_slower(knob):
    m = TRANSFORMERS["llama3-70b"]
    base = get("H100-SXM")
    b = np.array([1.0, 8, 64])
    t0 = inference.serve(m, base, batch=b, tp=8)["tpot_s"]
    t1 = inference.serve(m, base.scaled(**{knob: 2.0}), batch=b, tp=8)["tpot_s"]
    assert np.all(t1 <= t0 + 1e-15)


def test_decode_is_bandwidth_bound_and_prefill_compute_bound():
    m = TRANSFORMERS["llama3-8b"]
    hw = get("H100-SXM")
    dec = inference.step(m, hw, batch=1, new_tokens=1, past=1024)
    pre = inference.step(m, hw, batch=8, new_tokens=2048, past=0)
    ai_dec = dec.flops / dec.hbm_bytes
    ai_pre = pre.flops / pre.hbm_bytes
    assert ai_dec < hw.ridge_point < ai_pre


def test_serve_broadcast_equals_loop():
    m = TRANSFORMERS["llama3-70b"]
    hws = [get("H100-SXM"), get("MI300X"), get("B200")]
    hw = stack(hws)
    tp = np.array([[1.0, 2, 4, 8]])
    bt = np.array([[1.0, 16, 64, 256]])
    vec = inference.serve(m, hw, batch=bt, tp=tp, wq="fp8", kvq="fp8")
    for i, h in enumerate(hws):
        for j in range(4):
            s = inference.serve(m, h, batch=float(bt[0, j]), tp=float(tp[0, j]), wq="fp8", kvq="fp8")
            for k in ("ttft_s", "tpot_s", "throughput_per_device", "memory_bytes", "fits"):
                assert np.isclose(np.asarray(vec[k])[i, j], s[k], rtol=1e-12), k


def test_train_broadcast_equals_loop():
    m = TRANSFORMERS["llama3-8b"]
    hws = [get("H100-SXM"), get("B200")]
    hw = stack(hws)
    tp = np.array([[1.0, 2, 8]])
    pp = np.array([[1.0, 4, 2]])
    vec = training.train_step(m, hw, seq=4096, global_batch=256, tp=tp, pp=pp, dp=64 / (tp * pp), mbs=1)
    for i, h in enumerate(hws):
        for j in range(3):
            s = training.train_step(m, h, seq=4096, global_batch=256, tp=float(tp[0, j]), pp=float(pp[0, j]),
                                    dp=64 / float(tp[0, j] * pp[0, j]), mbs=1)
            assert np.isclose(np.asarray(vec["step_time_s"])[i, j], s["step_time_s"], rtol=1e-12)
            mem = np.broadcast_to(vec["memory_bytes"], (2, 3))
            assert np.isclose(mem[i, j], s["memory_bytes"], rtol=1e-12)


def test_dlrm_broadcast_equals_loop():
    c = DLRMS["dlrm-dcnv2"]
    hws = [get("H100-SXM"), get("MI300X")]
    hw = stack(hws)
    b = np.array([[1024.0, 8192, 65536]])
    vec = dlrm.infer(c, hw, batch=b, n_dev=2)
    for i, h in enumerate(hws):
        for j in range(3):
            s = dlrm.infer(c, h, batch=float(b[0, j]), n_dev=2)
            assert np.isclose(np.asarray(vec["latency_s"])[i, j], s["latency_s"], rtol=1e-12)


def test_pipeline_bubble_formula():
    m = TRANSFORMERS["llama3-8b"]
    hw = get("H100-SXM")
    r1 = training.train_step(m, hw, seq=2048, global_batch=64, tp=1, pp=4, dp=1, mbs=1, vpp=1)
    r2 = training.train_step(m, hw, seq=2048, global_batch=64, tp=1, pp=4, dp=1, mbs=1, vpp=2)
    assert np.isclose(r1["breakdown"]["pp_bubble"], 2 * r2["breakdown"]["pp_bubble"])
    r0 = training.train_step(m, hw, seq=2048, global_batch=64, tp=1, pp=1, dp=1, mbs=1)
    assert r0["breakdown"]["pp_bubble"] == 0


def test_moe_expert_parallel_moves_traffic_to_alltoall():
    m = TRANSFORMERS["mixtral-8x7b"]
    hw = get("H100-SXM")
    tp_mode = inference.step(m, hw, batch=64, new_tokens=1, past=1024, tp=8, ep=1)
    ep_mode = inference.step(m, hw, batch=64, new_tokens=1, past=1024, tp=8, ep=8)
    assert "moe_alltoall" in ep_mode.breakdown and "moe_alltoall" not in tp_mode.breakdown


def test_zipf_hit_rate_limits():
    assert dlrm.zipf_hit_rate(1e6, 1e6, 1.05) == pytest.approx(1.0)
    h = dlrm.zipf_hit_rate(np.array([1e3, 1e4, 1e5]), 1e6, 1.05)
    assert np.all(np.diff(h) > 0) and h[-1] < 1


def test_all_presets_run():
    m = TRANSFORMERS["llama3-8b"]
    for name, hw in PRESETS.items():
        r = inference.serve(m, hw, batch=4, prompt=512, gen=64)
        assert np.isfinite(r["tpot_s"]) and r["tpot_s"] > 0, name
