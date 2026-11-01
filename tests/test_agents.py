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


# ---- v2: free δ in the β-δ models and weekday bias (DECISIONS D-038) ----

def test_qhn_beta1_equals_exp_any_delta():
    for d in (0.6, 0.9, 1.0):
        a = log_policy("QHN", 1.0, 0.01, 30.0, R, T, dtype=np.float64, f=0.05, delta=d)
        b = log_policy("EXP", d, 0.01, 30.0, R, T, dtype=np.float64, f=0.05)
        assert np.allclose(a, b)


def test_qhs_beta1_matches_exp_for_large_lambda():
    a = log_policy("QHS", 1.0, 0.01, 1e5, R, T, dtype=np.float64, f=0.05, delta=0.8)
    b = log_policy("EXP", 0.8, 0.01, 1e5, R, T, dtype=np.float64, f=0.05)
    assert np.mean(np.argmax(a, -1) == np.argmax(b, -1)) > 0.99


def test_lower_delta_more_last_minute():
    """With a fixed β, a smaller δ concentrates effort near the deadline."""
    hi = expected_effort(log_policy("QHN", 0.8, 0.01, 100.0, R, T, dtype=np.float64, f=0.02, delta=1.0))
    lo = expected_effort(log_policy("QHN", 0.8, 0.01, 100.0, R, T, dtype=np.float64, f=0.02, delta=0.7))
    assert lo[0, 10:, 0].mean() < hi[0, 10:, 0].mean()


def test_weekday_bias():
    bias = np.zeros(T)
    bias[3] = 2.0
    for m in ("EXP", "QHN", "QHS"):
        base = log_policy(m, 0.8, 0.01, 30.0, R, T, dtype=np.float64, f=0.05)
        same = log_policy(m, 0.8, 0.01, 30.0, R, T, dtype=np.float64, f=0.05, bias=np.zeros(T))
        b = log_policy(m, 0.8, 0.01, 30.0, R, T, dtype=np.float64, f=0.05, bias=bias)
        assert np.allclose(base, same)
        assert (np.exp(b[0, 3, :, 0]) < np.exp(base[0, 3, :, 0])).all()     # less resting on the biased day
        if m != "QHS":                                                        # naive: other days unchanged
            assert np.allclose(np.delete(b, 3, axis=1), np.delete(base, 3, axis=1))


def test_urgency_model():
    from akrasia.policy_tables import table
    # u = 0: plain undiscounted planner (EXP δ = 1)
    a = log_policy("URG", 0.0, 0.01, 30.0, R, T, dtype=np.float64, f=0.05)
    b = log_policy("EXP", 1.0, 0.01, 30.0, R, T, dtype=np.float64, f=0.05)
    assert np.allclose(a, b)
    # urgency makes choices more deterministic near the deadline only
    def ent(lp):
        return -(np.exp(lp) * lp).sum(-1)
    hi = log_policy("URG", 20.0, 0.01, 30.0, R, T, dtype=np.float64, f=0.05)
    assert ent(hi)[0, 0].mean() < ent(a)[0, 0].mean()
    assert abs(ent(hi)[0, -1].mean() - ent(a)[0, -1].mean()) < abs(ent(hi)[0, 0].mean() - ent(a)[0, 0].mean())
    # table path equals direct path
    cfg = {"e_max": EMAX, "t_max": T, "grid": {"u": {"kind": "geom", "lo": 0.1, "hi": 10, "n": 3, "include_zero": True},
           "c": {"kind": "lin", "lo": 0.01, "hi": 0.01, "n": 1}, "f": {"kind": "lin", "lo": 0.05, "hi": 0.05, "n": 1},
           "lam": {"kind": "geom", "lo": 10, "hi": 30, "n": 2}}}
    tab, gr = table("URG", KAPPA, cfg)
    ref = log_policy("URG", gr["disc"], gr["c"], gr["lam"], R, T, f=gr["f"])
    assert np.abs(tab - ref).max() < 1e-5
