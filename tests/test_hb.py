import numpy as np

from akrasia import hb


def _env(deadlines=(0, 0, 0)):
    return hb.Env(tau_start=10, lengths=(3, 3, 3), deadlines=deadlines, r=1.0)


def _th(n, **kw):
    base = {"disc": np.full(n, 0.95), "delta": np.full(n, 1.0), "c": np.full(n, 0.05), "f": np.full(n, 0.2),
            "lam": np.full(n, 3.0)}
    base.update({k: np.full(n, v) for k, v in kw.items()})
    return base


def test_policy_normalised_and_feasible():
    lp = hb.log_policy("QHN", _th(2, disc=0.6), _env())
    p = np.exp(lp.astype(np.float64))
    assert np.allclose(p.sum(-1), 1, atol=1e-5)
    Pt = 9
    for P in range(Pt + 1):
        assert np.allclose(p[:, :, P, Pt - P + 1:], 0)          # cannot do more pages than are left


def test_qhn_beta1_equals_exp():
    a = hb.log_policy("QHN", _th(1, disc=1.0, delta=0.95), _env((6, 3, 0)), dtype=np.float64)
    b = hb.log_policy("EXP", _th(1, disc=0.95), _env((6, 3, 0)), dtype=np.float64)
    assert np.allclose(a, b)


def test_interim_deadlines_pull_work_forward_for_precise_agents():
    rng = np.random.default_rng(0)
    th = _th(2000, disc=0.5, lam=20.0)
    early = []
    for dl in ((0, 0, 0), (6, 3, 0)):
        pages = hb.simulate(hb.log_policy("QHN", th, _env(dl)), _env(dl), rng)
        early.append(pages[:, :8].sum(1).mean())                  # pages done before the last 3 days
    assert early[1] > early[0]
