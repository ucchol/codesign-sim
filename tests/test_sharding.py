"""Numerical checks of the load balancing theorems the sharding analysis relies on."""
import numpy as np
import pytest

from codesign.games import sharding as G


@pytest.mark.parametrize("m", [2, 3, 4, 5, 6, 8])
def test_graham_lpt_bound_is_tight(m):
    w = G.graham_tight_instance(m)
    opt, _ = G.optimal_milp(w, m)
    assert G.makespan(w, G.lpt(w, m), m) / opt == pytest.approx(G.lpt_bound(m), rel=1e-12)


def test_pure_poa_tight_for_two_devices():
    w = np.array([2.0, 2, 1, 1])
    worst, best = G.worst_and_best_nash(w, 2)
    opt, _ = G.optimal_bnb(w, 2)
    assert worst / opt == pytest.approx(G.poa_bound(2))
    assert best == opt          # price of stability is 1 here


def test_poa_and_lpt_bounds_hold_on_random_instances():
    rng = np.random.default_rng(0)
    for _ in range(300):
        m = int(rng.integers(2, 4))
        n = int(rng.integers(3, 8))
        w = rng.integers(1, 30, n).astype(float)
        opt, _ = G.optimal_bnb(w, m)
        worst, _ = G.worst_and_best_nash(w, m)
        assert worst / opt <= G.poa_bound(m) + 1e-12
        assert G.makespan(w, G.lpt(w, m), m) / opt <= G.lpt_bound(m) + 1e-12


def test_best_response_dynamics_converge_and_potential_decreases():
    rng = np.random.default_rng(1)
    for _ in range(100):
        m = int(rng.integers(2, 9))
        w = rng.pareto(1.2, int(rng.integers(5, 60))) + 0.1
        a, moves, trace = G.best_response_dynamics(w, m, rng=rng)
        assert G.is_nash(w, a, m)
        assert all(b < a_ for a_, b in zip(trace, trace[1:]))


def test_two_exact_solvers_agree():
    rng = np.random.default_rng(2)
    for _ in range(60):
        m = int(rng.integers(2, 5))
        w = rng.integers(1, 50, int(rng.integers(4, 13))).astype(float)
        a, _ = G.optimal_milp(w, m)
        b, _ = G.optimal_bnb(w, m)
        assert a == pytest.approx(b)


def test_lpt_is_a_nash_equilibrium():
    rng = np.random.default_rng(3)
    for _ in range(100):
        m = int(rng.integers(2, 8))
        w = rng.uniform(0.1, 10, int(rng.integers(3, 40)))
        assert G.is_nash(w, G.lpt(w, m), m)


def test_memory_capacity_constraint_respected():
    rng = np.random.default_rng(4)
    w = rng.uniform(1, 10, 12)
    mem = rng.uniform(1, 5, 12)
    cap = mem.sum() / 3 * 1.15
    val, a = G.optimal_milp(w, 3, mem=mem, cap=cap)
    for j in range(3):
        assert mem[a == j].sum() <= cap + 1e-9
    assert val >= G.optimal_bnb(w, 3)[0] - 1e-9
