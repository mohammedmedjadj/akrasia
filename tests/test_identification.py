import numpy as np

from akrasia.agents import log_policy, reward_saturating, simulate
from akrasia.identification import fisher, to_theta

CFG = {"t_max": 10, "e_max": 30, "grid": {"c": {"lo": 0.003}}}


def test_fisher_matches_monte_carlo_score_outer_product():
    """Exact state propagation equals the Monte-Carlo average of score outer products."""
    phi = np.array([np.log(1 - 0.9), np.log(0.05), np.log(30.0)])
    I = fisher("EXP", phi, 6.0, {10: 1}, CFG, None)
    assert np.allclose(I, I.T) and np.linalg.eigvalsh(I).min() > -1e-9
    R = reward_saturating(np.arange(CFG["e_max"] + 1), 6.0)
    eps = 1e-3
    P = np.vstack([phi] + [phi + s * eps * np.eye(3)[j] for j in range(3) for s in (1, -1)])
    th = to_theta("EXP", P)
    lp = log_policy("EXP", th["disc"], 0.003, th["lam"], R, 10, dtype=np.float64, f=th["f"], delta=th["delta"])
    rng = np.random.default_rng(0)
    n = 20000
    acts = simulate(np.repeat(lp[:1], n, 0), np.full(n, 10), rng, CFG["e_max"])
    E = np.concatenate([np.zeros((n, 1), int), np.cumsum(acts, 1)[:, :-1]], 1).clip(max=CFG["e_max"])
    tau = np.arange(9, -1, -1)
    score = np.zeros((n, 3))
    for j in range(3):
        g = (lp[1 + 2 * j] - lp[2 + 2 * j]) / (2 * eps)
        score[:, j] = g[tau[None, :], E, acts].sum(1)
    I_mc = score.T @ score / n
    assert np.allclose(I, I_mc, rtol=0.1, atol=0.05 * np.abs(I).max())


def test_precise_choices_identify_beta_better():
    phi = lambda lam: np.array([0.0, np.log(0.1), np.log(0.03), np.log(lam)])
    se = [np.sqrt(np.linalg.pinv(fisher("QHN", phi(lam), 6.0, {10: 1}, CFG, None))[0, 0]) for lam in (10.0, 300.0)]
    assert se[1] < se[0]
