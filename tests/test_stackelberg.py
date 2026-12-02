"""The co-design game: solver agreement, equilibrium orderings and limits of the QSE."""
import numpy as np
import pytest

from codesign import ppa
from codesign.games import stackelberg as SG

W = SG.default_workloads()
SMALL = SG.DesignSpace(np.array([600.0, 1000, 1400, 1800]), np.array([32.0, 128, 512]),
                       np.array([4.0, 6, 8]), np.array([225.0, 900]))


@pytest.fixture(scope="module")
def tables():
    F, S, H, L = SMALL.grid()
    return [SG.payoff_table(w, F, S, H, L) for w in W]


@pytest.mark.parametrize("model,lam", [("sse", 0), ("wse", 0), ("team", 0), ("qse", 1), ("qse", 10), ("qse", 100)])
def test_branch_and_bound_matches_exhaustive(model, lam):
    e = SG.solve_exhaustive(SMALL, W, model, lam)
    b = SG.solve_branch_and_bound(SMALL, W, model, lam, leaf=4)
    assert b.design == e.design and b.value == pytest.approx(e.value, abs=1e-12)


def test_branch_and_bound_matches_exhaustive_default_space():
    e = SG.solve_exhaustive(SG.DesignSpace.default(), W, "sse")
    b = SG.solve_branch_and_bound(SG.DesignSpace.default(), W, "sse")
    assert b.design == e.design and b.evaluated < e.evaluated


def test_equilibrium_ordering(tables):
    for t in tables:
        team, _ = SG.follower_value(t, "team")
        sse, _ = SG.follower_value(t, "sse")
        wse, _ = SG.follower_value(t, "wse")
        ok = np.isfinite(team)
        assert np.all(team[ok] >= sse[ok] - 1e-12) and np.all(sse[ok] >= wse[ok] - 1e-12)


def test_qse_limits(tables):
    for t in tables:
        sse, _ = SG.follower_value(t, "sse")
        wse, _ = SG.follower_value(t, "wse")
        hi, _ = SG.follower_value(t, "qse", lam=1e7)
        zero, _ = SG.follower_value(t, "qse", lam=0.0)
        ok = np.isfinite(sse)
        # infinite rationality lands between the tie breaking extremes
        assert np.all(hi[ok] <= sse[ok] + 1e-6) and np.all(hi[ok] >= wse[ok] - 1e-6)
        # zero rationality is the uniform average over feasible configurations
        uniform = np.array([t.u_leader[i, t.feasible[i]].mean() if t.feasible[i].any() else -np.inf
                            for i in range(len(sse))])
        assert np.allclose(zero[ok], uniform[ok])


def test_qse_policy_is_a_distribution(tables):
    for t in tables:
        _, pol = SG.follower_value(t, "qse", lam=5.0)
        rows = t.feasible.any(axis=1)
        assert np.allclose(pol[rows].sum(axis=1), 1.0)
        assert np.all(pol[~t.feasible] == 0)


def test_monotone_in_resources():
    """Premise of the branch and bound: best follower throughput never falls when any resource grows."""
    rng = np.random.default_rng(0)
    for _ in range(40):
        lo = np.array([rng.uniform(300, 2500), rng.uniform(8, 512), rng.integers(2, 9), rng.uniform(150, 1800)])
        hi = lo * np.array([rng.uniform(1, 1.6), rng.uniform(1, 3), 1, rng.uniform(1, 2)])
        hi[2] = min(8, lo[2] + rng.integers(0, 3))
        for w in W:
            a = SG.payoff_table(w, *[[x] for x in lo])
            b = SG.payoff_table(w, *[[x] for x in hi])
            best = lambda t: np.max(np.where(t.feasible, t.u_follower, -np.inf))
            assert best(b) >= best(a) - 1e-12, w.name


def test_upper_bound_is_valid_per_design(tables):
    F, S, H, L = SMALL.grid()
    ref = SG.reference_values(W, None, "sse")
    v = SG.leader_objective(tables, W, ref, "sse")
    floor, feas = SG._tco_floor(F, S, H, L, ppa.PPAParams())
    ub = sum(w.weight / 3 * (np.max(np.where(t.feasible, t.u_follower, -np.inf), axis=1)
                             + np.log(3600) - np.log(floor) - r) for w, t, r in zip(W, tables, ref))
    assert np.all(v[feas] <= ub[feas] + 1e-12)
