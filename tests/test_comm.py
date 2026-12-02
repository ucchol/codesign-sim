"""Collective closed forms against a step by step execution of the ring algorithm."""
import numpy as np
import pytest

from codesign import comm


@pytest.mark.parametrize("p", [2, 3, 4, 8, 16])
@pytest.mark.parametrize("n", [240, 4800])
def test_ring_allreduce_time_and_result(p, n):
    rng = np.random.default_rng(p * n)
    data = rng.standard_normal((p, n)).astype(np.float32)
    bw, alpha = 50e9, 2e-6
    out, t_sim, sent = comm.simulate_ring_allreduce(data, bw, alpha)
    # every rank ends with the exact sum
    assert np.allclose(out, data.astype(np.float64).sum(axis=0), atol=1e-4)
    # time equals the closed form exactly when chunks are equal
    assert np.isclose(t_sim, comm.allreduce_time(data.nbytes / p, p, bw, alpha), rtol=1e-12)
    # bandwidth optimality: each link carries 2 (p-1)/p of the buffer
    assert sent == pytest.approx(2 * (p - 1) / p * n * 4)


def test_single_rank_is_free():
    assert comm.allreduce_time(1e9, 1, 1e9, 1e-6) == 0.0
    assert comm.alltoall_time(1e9, 1, 1e9, 1e-6) == 0.0


def test_group_link_selects_fabric():
    from codesign.hardware import get
    hw = get("H100-SXM")
    bw_in, _ = comm.group_link(hw, 8, 1)
    bw_out, _ = comm.group_link(hw, 64, 8)
    assert bw_in == 450e9 and bw_out == 50e9


def test_vectorised_over_group_size():
    p = np.array([1, 2, 4, 8])
    t = comm.allreduce_time(1e6, p, 1e10, 0.0)
    assert t[0] == 0 and np.all(np.diff(t) > 0)
    assert np.allclose(t, 2 * (p - 1) / p * 1e-4)
