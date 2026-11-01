import numpy as np
import pytest

from akrasia.agents import log_policy, reward_saturating, simulate

T, EMAX, KAPPA = 20, 60, 10.0
R = reward_saturating(np.arange(EMAX + 1), KAPPA)


def expected_effort(lp):
    return (np.exp(lp) * np.arange(4)).sum(-1)


def test_policies_normalised():
    for m, d in [("EXP", 0.95), ("HYP", 0.2), ("QHN", 0.7), ("QHS", 0.7)]:
        lp = log_policy(m, d, 0.01, 50.0, R, T, dtype=np.float64)
        assert lp.shape == (1, T, EMAX + 1, 4)
        assert np.allclose(np.exp(lp).sum(-1), 1.0)


def test_qhn_beta1_equals_exp_delta1():
    a = log_policy("QHN", 1.0, 0.01, 30.0, R, T, dtype=np.float64)
    b = log_policy("EXP", 1.0, 0.01, 30.0, R, T, dtype=np.float64)
    assert np.allclose(a, b)


def test_hyp_k0_equals_exp_delta1():
    a = log_policy("HYP", 0.0, 0.01, 30.0, R, T, dtype=np.float64)
    b = log_policy("EXP", 1.0, 0.01, 30.0, R, T, dtype=np.float64)
    assert np.allclose(a, b)


def test_qhs_equals_qhn_at_beta1_for_large_lambda():
    lam = 1e5
    a = log_policy("QHS", 1.0, 0.01, lam, R, T, dtype=np.float64)
    b = log_policy("QHN", 1.0, 0.01, lam, R, T, dtype=np.float64)
    assert np.mean(np.argmax(a, -1) == np.argmax(b, -1)) > 0.99


def test_qhs_differs_from_qhn_when_present_biased():
    a = log_policy("QHS", 0.5, 0.01, 50.0, R, T, dtype=np.float64)
    b = log_policy("QHN", 0.5, 0.01, 50.0, R, T, dtype=np.float64)
    assert not np.allclose(a, b)


@pytest.mark.parametrize("model,disc", [("EXP", 0.95), ("HYP", 0.2), ("QHN", 0.7), ("QHS", 0.7)])
def test_higher_cost_less_effort(model, disc):
    lo = expected_effort(log_policy(model, disc, 0.002, 50.0, R, T, dtype=np.float64))
    hi = expected_effort(log_policy(model, disc, 0.05, 50.0, R, T, dtype=np.float64))
    assert hi[0, :, :20].mean() < lo[0, :, :20].mean()


@pytest.mark.parametrize("model,disc", [("EXP", 0.95), ("HYP", 0.2), ("QHN", 0.7), ("QHS", 0.7)])
def test_higher_lambda_more_deterministic(model, disc):
    def entropy(lp):
        return -(np.exp(lp) * lp).sum(-1).mean()
    lo = entropy(log_policy(model, disc, 0.01, 5.0, R, T, dtype=np.float64))
    hi = entropy(log_policy(model, disc, 0.01, 500.0, R, T, dtype=np.float64))
    assert hi < lo


def test_present_bias_delays_effort():
    """Lower β → less effort far from the deadline (procrastination)."""
    patient = expected_effort(log_policy("QHN", 1.0, 0.01, 100.0, R, T, dtype=np.float64))
    biased = expected_effort(log_policy("QHN", 0.4, 0.01, 100.0, R, T, dtype=np.float64))
    assert biased[0, 10:, 0].mean() < patient[0, 10:, 0].mean()


def test_simulate_shapes_and_range():
    lp = log_policy("QHN", np.array([0.6, 0.9]), 0.01, 50.0, R, T)
    acts = simulate(lp, np.array([T, 10]), np.random.default_rng(0))
    assert acts.shape == (2, T)
    assert (acts[0] >= 0).all() and (acts[1, :10] >= 0).all() and (acts[1, 10:] == -1).all()
