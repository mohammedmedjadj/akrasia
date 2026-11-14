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


def test_loglik_stream_matches_table():
    """Streamed float32 likelihoods (A18.2) equal the table-based ones."""
    import scipy.sparse as sp

    from akrasia.fit import loglik
    from akrasia.stopfit import loglik_stream, table_stop
    cfg = {"t_max": 10, "e_max": 20, "c": 0.003, "plan": "max",
           "grid": {"QHN": {"disc": {"kind": "values", "values": [0.3, 1.0]}, "delta": {"kind": "values", "values": [0.95, 1.0]},
                            "c": {"kind": "values", "values": [0.003, 0.02]}, "f": {"kind": "values", "values": [0.0, 0.1]},
                            "lam": {"kind": "values", "values": [5.0, 50.0]}, "h": {"kind": "values", "values": [0.0]},
                            "lam_s": {"kind": "values", "values": [30.0, 300.0]},
                            "omega": {"kind": "values", "values": [0.0, 0.5]}}}}
    bg = np.full((10, 4), 0.25)
    rng = np.random.default_rng(0)
    joint, marg, _ = table_stop("QHN", 8.0, cfg, background=bg)
    cj = rng.integers(0, 2, (5, 10, 21, 8)).astype(np.float32)
    cj[:, 0, :, 0::2] = 0                              # "continue" is impossible on the deadline day (log π = −inf)
    Nj = sp.csr_matrix(cj.reshape(5, -1))
    Nm = sp.csr_matrix(rng.integers(0, 2, (5, 10 * 21 * 4)).astype(np.float32))
    (a, b), _ = loglik_stream("QHN", 8.0, cfg, [(Nj, "joint"), (Nm, "effort")], background=bg, chunk=7)
    assert a.shape == (5, 128) and b.shape == (5, 128)
    assert np.allclose(a, loglik(Nj, joint), rtol=1e-5, atol=1e-2)
    assert np.allclose(b, loglik(Nm, marg), rtol=1e-5, atol=1e-2)


def test_sophisticated_equals_noise_aware_naive_without_present_bias():
    """With β = 1 the sophisticated agent ("soph") and the noise-aware naive agent ("soft") coincide; with β < 1 they differ."""
    kw = {"f": 0.02, "delta": 0.98, "h": 0.0, "lam_s": 300.0, "dtype": np.float64}
    a = log_policy_stop("QHN", [1.0], 0.003, [20.0], R, 10, plan="soph", **kw)
    b = log_policy_stop("QHN", [1.0], 0.003, [20.0], R, 10, plan="soft", **kw)
    assert np.allclose(np.exp(a), np.exp(b))
    a = log_policy_stop("QHN", [0.4], 0.003, [20.0], R, 10, plan="soph", **kw)
    b = log_policy_stop("QHN", [0.4], 0.003, [20.0], R, 10, plan="soft", **kw)
    assert np.allclose(np.exp(a).sum(-1), 1.0)
    assert np.abs(np.exp(a) - np.exp(b)).max() > 1e-3


def test_sophisticated_matches_direct_recursion():
    """The sophisticated policy equals a direct scalar implementation of the recursion (prereg A20):
    W_0(E) = Σ_e π_0(e)[−C(e) + R(E+e)];  Q_s = −C + β δ^τ R,  Q_c = −C − h + β δ W_{τ−1};
    W_τ(E) = Σ_e π_τ(e)[p_s(−C + δ^τ R) + (1 − p_s)(−C − h + δ W_{τ−1}(E+e))]."""
    beta, delta, c, f, lam, lam_s, h, T = 0.5, 0.95, 0.01, 0.03, 15.0, 80.0, 0.002, 5
    n_e = R.size
    cost = np.array([0.0] + [c * e * e + f for e in (1, 2, 3)])
    got = np.exp(log_policy_stop("QHN", [beta], c, [lam], R, T, f=f, delta=delta, h=h, lam_s=lam_s, plan="soph",
                                 dtype=np.float64)[0])
    W = np.zeros(n_e)
    for tau in range(T):
        Wn = np.zeros(n_e)
        for E in range(n_e):
            En = np.minimum(E + np.arange(4), n_e - 1)
            if tau == 0:
                Qs = -cost + R[En]
                pe = np.exp(lam * Qs - np.logaddexp.reduce(lam * Qs))
                assert np.allclose(got[0, E, 1::2], pe) and np.allclose(got[0, E, 0::2], 0.0)
                Wn[E] = (pe * Qs).sum()
                continue
            Qs = -cost + beta * delta ** tau * R[En]
            Qc = -cost - h + beta * delta * W[En]
            V = np.maximum(Qs, Qc)
            pe = np.exp(lam * V - np.logaddexp.reduce(lam * V))
            ps = 1.0 / (1.0 + np.exp(-lam_s * (Qs - Qc)))
            assert np.allclose(got[tau, E, 1::2], pe * ps, atol=1e-10)
            assert np.allclose(got[tau, E, 0::2], pe * (1 - ps), atol=1e-10)
            Wn[E] = (pe * (ps * (-cost + delta ** tau * R[En]) + (1 - ps) * (-cost - h + delta * W[En]))).sum()
        W = Wn
