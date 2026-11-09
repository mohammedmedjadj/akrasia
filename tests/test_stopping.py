import numpy as np

from akrasia.agents import reward_saturating
from akrasia.stopping import SUBMIT_OF, log_policy_stop, simulate_stop

R = reward_saturating(np.arange(31), 8.0)


def test_probabilities_and_forced_submission():
    lp = log_policy_stop("QHN", [0.7], 0.003, [50.0], R, 10, f=0.05, delta=0.95)
    p = np.exp(lp.astype(np.float64))
    assert np.allclose(p.sum(-1), 1, atol=1e-5)
    assert np.allclose(p[0, 0][..., SUBMIT_OF == 0], 0)          # τ = 0: must submit


def test_qhn_beta1_equals_exp():
    a = log_policy_stop("QHN", [1.0], 0.003, [30.0], R, 10, f=0.05, delta=0.9, dtype=np.float64)
    b = log_policy_stop("EXP", [0.9], 0.003, [30.0], R, 10, f=0.05, dtype=np.float64)
    assert np.allclose(a, b)


def test_precise_exponential_agent_works_late_and_submits_on_deadline_day():
    """δ < 1 makes later effort cheaper; with a tiny holding cost a precise agent works at the end and
    submits on the deadline day."""
    rng = np.random.default_rng(0)
    lp = log_policy_stop("EXP", np.full(200, 0.98), 0.003, np.full(200, 1000.0), R, 10, f=0.03, h=0.001,
                         lam_s=1000.0)
    acts, sub = simulate_stop(lp, np.full(200, 10), rng)
    assert (sub == 9).mean() > 0.95
    assert acts[:, -3:].sum() > 3 * acts[:, :3].sum()


def test_no_empty_early_submission_without_holding_cost():
    """With h = 0 and a cheap task, agents do not hand in early with nothing done."""
    rng = np.random.default_rng(1)
    lp = log_policy_stop("EXP", np.full(2000, 0.95), 0.003, np.full(2000, 300.0), R, 10, f=0.0, h=0.0)
    acts, sub = simulate_stop(lp, np.full(2000, 10), rng)
    E_at_sub = np.array([a[a >= 0].sum() for a in acts])
    assert (E_at_sub > 0).mean() > 0.95


def test_background_mixture_limits():
    bg = np.tile(np.array([0.7, 0.1, 0.1, 0.1]), (10, 1))
    base = log_policy_stop("EXP", [0.95], 0.003, [30.0], R, 10, f=0.05, h=0.001, dtype=np.float64)
    w0 = log_policy_stop("EXP", [0.95], 0.003, [30.0], R, 10, f=0.05, h=0.001, dtype=np.float64, omega=[0.0], background=bg)
    assert np.allclose(base, w0)
    w1 = log_policy_stop("EXP", [0.95], 0.003, [30.0], R, 10, f=0.05, h=0.001, dtype=np.float64, omega=[1.0], background=bg)
    pe = np.exp(w1[0]).reshape(10, 31, 4, 2).sum(-1)              # effort marginal
    assert np.allclose(pe, bg[:, None, :])
