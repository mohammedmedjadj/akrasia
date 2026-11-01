import numpy as np
import pytest

jax = pytest.importorskip("jax")

from akrasia import neural_discount as nd  # noqa: E402
from akrasia.agents import log_policy, reward_saturating  # noqa: E402


def test_learned_planner_matches_qhn_when_curve_is_beta():
    """With D(s≥1) ≈ β (one big step then flat) and a tiny temperature, the learned planner ≈ QHN."""
    T, E = 8, 24
    R = reward_saturating(np.arange(E + 1), 6.0).astype(np.float32)
    beta = 0.6
    w = np.full(T - 1, -30.0, dtype=np.float32)
    w[0] = np.log(np.expm1(-np.log(beta)))          # softplus(w0) = −ln β
    lp = nd.log_policy_learned(jax.numpy.asarray(w), jax.numpy.log(jax.numpy.array([0.05])),
                               jax.numpy.log(jax.numpy.array([30.0])), jax.numpy.asarray(R), 0.003, T, 1e-4)
    ref = log_policy("QHN", beta, 0.003, 30.0, R.astype(np.float64), T, dtype=np.float64, f=0.05)
    assert np.abs(np.asarray(lp) - ref).max() < 2e-2


def test_discount_curve_monotone():
    D = np.asarray(nd.discount_curve(jax.numpy.asarray(np.random.default_rng(0).normal(size=10)), 11))
    assert D[0] == 1.0 and np.all(np.diff(D) <= 0)
