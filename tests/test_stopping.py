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
    acts, _ = simulate_stop(lp, np.full(2000, 10), rng)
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


def test_count_matrices_truncate_at_submission_and_censor():
    from akrasia.stopfit import N_ACT, count_matrices
    T, e_max = 10, 30
    seqs = [[1, 0, 2, 3, 1], [0, 1, 1, 0, 2]]
    # unit 0 submitted 1 day early (day index 3 of 5); unit 1 submitted late (censored at the deadline)
    Nj, Nm = count_matrices(np.array([0, 1]), seqs, [-1, 2], [True, True], [5, 5], 2, T, e_max)
    assert Nj[0].sum() == 4 and Nm[0].sum() == 4                    # days after submission dropped
    assert Nj[1].sum() == 5
    cols = Nj[0].indices
    flat = cols % N_ACT
    assert (flat % 2 == 1).sum() == 1 and 2 * 3 + 1 in flat          # submit flag only on the submission day (e = 3)


def test_background_levels_from_post_submission_days():
    import polars as pl

    from akrasia.stopfit import background_levels
    t = pl.DataFrame({"effort": [[0, 0, 3, 0, 0, 0, 0]], "submission_rel_deadline": [-4], "submitted": [True], "H": [7]})
    bg = background_levels(t, 14)
    assert bg.shape == (14, 4) and np.allclose(bg.sum(1), 1)
    assert bg[:4, 0].min() > bg[:4, 3].max()                         # post-submission days were all inactive


def test_hyperbolic_k0_equals_undiscounted_exponential():
    bg = np.tile(np.array([0.7, 0.1, 0.1, 0.1]), (10, 1))
    kw = {"dtype": np.float64, "f": 0.05, "h": 0.002, "lam_s": 300.0}
    a = log_policy_stop("HYP", [0.0], 0.003, [30.0], R, 10, **kw)
    b = log_policy_stop("EXP", [1.0], 0.003, [30.0], R, 10, **kw)
    assert np.allclose(a, b)
    a = log_policy_stop("HYP", [0.0], 0.003, [30.0], R, 10, omega=[0.4], background=bg, **kw)
    b = log_policy_stop("EXP", [1.0], 0.003, [30.0], R, 10, omega=[0.4], background=bg, **kw)
    assert np.allclose(a, b)


def test_hyperbolic_steeper_discount_postpones_effort():
    """A larger k makes today's effort less attractive relative to the deadline reward."""
    p = [np.exp(log_policy_stop("HYP", [k], 0.003, [100.0], R, 10, f=0.02, h=0.0, lam_s=1000.0,
                                dtype=np.float64)[0, 8, 0]).reshape(4, 2).sum(1)[1:].sum() for k in (0.01, 1.0)]
    assert p[1] < p[0]
