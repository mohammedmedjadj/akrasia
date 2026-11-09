"""Expected Fisher information of an agent's parameters from one assessment window (prereg A8.3).

The state distribution over cumulative effort is propagated exactly under the agent's own policy,
so no sampling is needed. Transformed parameters φ:
  QHN: (logit β, log(1 − δ), log f, log λ);  EXP: (log(1 − δ), log f, log λ).
"""
from __future__ import annotations

import numpy as np

from akrasia.agents import log_policy, next_index, reward_saturating

EPS = 1e-3


def to_theta(model, phi):
    if model == "QHN":
        lb, l1d, lf, ll = phi.T
        return {"disc": 1 / (1 + np.exp(-lb)), "delta": 1 - np.exp(l1d), "f": np.exp(lf), "lam": np.exp(ll)}
    l1d, lf, ll = phi.T
    return {"disc": 1 - np.exp(l1d), "delta": np.ones(phi.shape[0]), "f": np.exp(lf), "lam": np.exp(ll)}


def fisher(model, phi0, kappa, H_counts, cfg, bias, eps=EPS):
    """Expected Fisher information per window [k, k] at φ0 (average over the H distribution)."""
    k = phi0.size
    T, e_max = cfg["t_max"], cfg["e_max"]
    R = reward_saturating(np.arange(e_max + 1), kappa)
    c = float(cfg["grid"]["c"]["lo"])
    P = np.vstack([phi0] + [phi0 + s * eps * np.eye(k)[j] for j in range(k) for s in (1, -1)])
    th = to_theta(model, P)
    lp = log_policy(model, th["disc"], c, th["lam"], R, T, dtype=np.float64, f=th["f"], delta=th["delta"],
                    bias=bias)
    logpi = lp[0]                                           # [T, E+1, 4]
    grad = np.stack([(lp[1 + 2 * j] - lp[2 + 2 * j]) / (2 * eps) for j in range(k)], -1)  # [T, E+1, 4, k]
    pi = np.exp(logpi)
    per_state = np.einsum("tea,teai,teaj->teij", pi, grad, grad)   # [T, E+1, k, k]
    nxt = next_index(e_max)
    I = np.zeros((k, k))
    tot = 0
    for H, cnt in H_counts.items():
        p = np.zeros(e_max + 1)
        p[0] = 1.0
        for tau in range(H - 1, -1, -1):
            I += cnt * np.einsum("e,eij->ij", p, per_state[tau])
            q = np.zeros(e_max + 1)
            np.add.at(q, nxt.ravel(), (p[:, None] * pi[tau]).ravel())
            p = q
        tot += cnt
    return I / tot


def fisher_stop(model, phi0, kappa, H_counts, cfg, bias, eps=EPS, lam_s=None, plan="max"):
    """Same as `fisher` for the submission-choice agents (akrasia.stopping): days are observed until
    the agent submits; each observation is the pair (effort, submit). φ has one more component than in
    `fisher`: log h (holding cost), last. ``lam_s`` (submission precision) and ``plan`` are fixed.
    Returns (information, expected submission day index)."""
    from akrasia.stopping import EFFORT_OF, SUBMIT_OF, log_policy_stop
    k = phi0.size
    T, e_max = cfg["t_max"], cfg["e_max"]
    R = reward_saturating(np.arange(e_max + 1), kappa)
    c = float(cfg["grid"]["c"]["lo"])
    P = np.vstack([phi0] + [phi0 + s * eps * np.eye(k)[j] for j in range(k) for s in (1, -1)])
    th = to_theta(model, P[:, :-1])
    lp = log_policy_stop(model, th["disc"], c, th["lam"], R, T, f=th["f"], delta=th["delta"], h=np.exp(P[:, -1]),
                         lam_s=lam_s, bias=bias, dtype=np.float64, plan=plan)
    pi = np.exp(lp[0])
    grad = np.stack([(lp[1 + 2 * j] - lp[2 + 2 * j]) / (2 * eps) for j in range(k)], -1)
    grad = np.where(np.isfinite(grad), grad, 0.0)          # impossible actions (τ = 0, continue)
    per_state = np.einsum("tea,teai,teaj->teij", pi, grad, grad)
    nxt = np.minimum(np.arange(e_max + 1)[:, None] + EFFORT_OF[None, :], e_max)   # [E+1, 8]
    cont = SUBMIT_OF == 0
    I = np.zeros((k, k))
    tot = 0
    exp_sub_day = 0.0
    for H, cnt in H_counts.items():
        p = np.zeros(e_max + 1)
        p[0] = 1.0
        for d, tau in enumerate(range(H - 1, -1, -1)):
            I += cnt * np.einsum("e,eij->ij", p, per_state[tau])
            stop_mass = (p[:, None] * pi[tau][:, ~cont]).sum()
            exp_sub_day += cnt * d * stop_mass
            q = np.zeros(e_max + 1)
            np.add.at(q, nxt[:, cont].ravel(), (p[:, None] * pi[tau][:, cont]).ravel())
            p = q
        tot += cnt
    return I / tot, exp_sub_day / tot
