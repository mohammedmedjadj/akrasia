"""The four agents (CLAUDE.md §6): EXP, HYP, QHN (naive planners) and QHS (sophisticated β-δ).

Everything is vectorised over a batch of n parameter vectors. The policy only depends on the number
of days left τ (not on the window length H), so a policy array indexed by τ = 0 … T−1 serves every
window with H ≤ T.

Conventions
-----------
- State: τ (days left, τ = 0 is the deadline day) and cumulative effort E ∈ {0, …, E_max}.
- Actions e ∈ {0, 1, 2, 3}; immediate cost c·e² + f·[e > 0] (f = fixed cost of getting started,
  DECISIONS.md D-022; f = 0 gives the original §6.1 cost); E' = min(E + e, E_max).
- Reward R(E) received on the deadline day, right after the last action (not discounted relative
  to that day's effort).
- Choice: softmax with inverse temperature λ over today's action values Q(e).
- Output arrays are indexed [n, τ, E, e].

Discount parameter ("disc") per model: EXP δ, HYP k, QHN β, QHS β.
"""
from __future__ import annotations

import numpy as np

MODELS = ("EXP", "HYP", "QHN", "QHS")
# URG: fifth competitor without discounting (prereg A6, DECISIONS D-043) — urgency-gated choices.
ALL_MODELS = MODELS + ("URG",)
DISC_NAME = {"EXP": "delta", "HYP": "k", "QHN": "beta", "QHS": "beta", "URG": "u"}
N_ACTIONS = 4
ACTIONS = np.arange(N_ACTIONS)
COST_SHAPE = ACTIONS.astype(np.float64) ** 2  # γ = 2


def reward_saturating(E: np.ndarray, kappa: float) -> np.ndarray:
    """R(E) = 1 − exp(−E / κ) (§6.1)."""
    return 1.0 - np.exp(-np.asarray(E, dtype=np.float64) / kappa)


def reward_step(E: np.ndarray, threshold: int) -> np.ndarray:
    """R(E) = 1 if E ≥ threshold else 0 (Zhang & Ma environment, §7)."""
    return (np.asarray(E) >= threshold).astype(np.float64)


def next_index(e_max: int) -> np.ndarray:
    """[E_max+1, 4] index of the next state."""
    return np.minimum(np.arange(e_max + 1)[:, None] + ACTIONS[None, :], e_max)


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def _cost(c: np.ndarray, f: np.ndarray) -> np.ndarray:
    """[n, 1, 4] immediate cost c·e² + f·[e > 0]."""
    return (c[:, None] * COST_SHAPE[None, :] + f[:, None] * (ACTIONS > 0)[None, :])[:, None, :]


def _as_batch(*arrays):
    out = [np.atleast_1d(np.asarray(a, dtype=np.float64)) for a in arrays]
    n = max(a.size for a in out)
    return [np.broadcast_to(a, (n,)).copy() for a in out]


def naive_q(model: str, disc, c, R: np.ndarray, T: int, f=0.0, delta=1.0) -> np.ndarray:
    """Today's action values Q[n, τ, E, e] of a naive planner (EXP, HYP or QHN), §6.2.

    R: terminal reward on the grid E = 0 … E_max. ``delta`` is the long-run daily factor of the β-δ
    models (QHN: D(0) = 1, D(s ≥ 1) = β δ^s; δ = 1 gives the §6.1 specification).
    """
    disc, c, f, delta = _as_batch(disc, c, f, delta)
    n = disc.size
    e_max = R.size - 1
    nxt = next_index(e_max)
    cost = _cost(c, f)                                            # [n, 1, 4]
    Q = np.empty((n, T, e_max + 1, N_ACTIONS))
    if model == "EXP":
        # time-consistent: Q_τ = −c e² + δ F_{τ−1}(E+e), Q_0 = −c e² + R(E+e)
        cont = np.broadcast_to(R[nxt], (n, e_max + 1, N_ACTIONS))
        F = None                                                  # value of the previous day (τ − 1)
        for tau in range(T):
            q = -cost + (cont if tau == 0 else disc[:, None, None] * F[:, nxt])
            Q[:, tau] = q
            F = q.max(axis=-1)
    elif model == "QHN":
        # Weights β δ^s for s ≥ 1 = (β δ) × exponential(δ) from tomorrow on, so
        # Q_τ = −cost + β δ F_{τ−1}(E+e) with F the exponential value function (F_0 = max[−cost + R]);
        # Q_0 = −cost + R(E+e). With δ = 1 this is Q_τ = −cost + β U_τ(E+e) (v1).
        cont = np.broadcast_to(R[nxt], (n, e_max + 1, N_ACTIONS))
        bd = (disc * delta)[:, None, None]
        dl = delta[:, None, None]
        for tau in range(T):
            if tau == 0:
                Q[:, 0] = -cost + cont
                F = Q[:, 0].max(axis=-1)
            else:
                Q[:, tau] = -cost + bd * F[:, nxt]
                F = (-cost + dl * F[:, nxt]).max(axis=-1)
    elif model == "HYP":
        # re-plan for every τ: D(s) = 1 / (1 + k s), s = 0 … τ
        for tau in range(T):
            V = (1.0 / (1.0 + disc * tau))[:, None] * R[None, :]          # V_{τ+1}
            for s in range(tau, 0, -1):
                D = (1.0 / (1.0 + disc * s))[:, None, None]
                V = (-D * cost + V[:, nxt]).max(axis=-1)
            Q[:, tau] = -cost + V[:, nxt]
    else:
        raise ValueError(f"not a naive model: {model}")
    return Q


def bias_logits(bias, T: int) -> np.ndarray:
    """[T, 1, 4] additive logit bias for working (e > 0) on each day τ (weekday effect, D-038)."""
    out = np.zeros((T, 1, N_ACTIONS))
    if bias is not None:
        out[:, 0, 1:] = np.asarray(bias, dtype=np.float64)[:T, None]
    return out


def urgency(u, T: int) -> np.ndarray:
    """[n, T] urgency gain g(τ) = 1 + u / (1 + τ): choices become more decisive near the deadline
    (in the spirit of urgency-gated evidence accumulation; Jagga, Srinivasan & Srivastava, 2021)."""
    u = np.atleast_1d(np.asarray(u, dtype=np.float64))
    return 1.0 + u[:, None] / (1.0 + np.arange(T)[None, :])


def log_policy(model: str, disc, c, lam, R: np.ndarray, T: int, dtype=np.float32, f=0.0, delta=1.0,
               bias=None) -> np.ndarray:
    """log π(e | τ, E) as [n, T, E_max+1, 4] for a batch of parameters (disc, c, λ, f, δ).

    bias: optional length-T array, logit bias added to every e > 0 on day τ (not anticipated by
    naive planners; anticipated by QHS through its model of future selves).
    """
    disc, c, lam, f, delta = _as_batch(disc, c, lam, f, delta)
    if model == "QHS":
        return _qhs_log_policy(disc, c, lam, R, T, f, delta, bias).astype(dtype)
    if model == "URG":
        # no discounting (δ = 1 planner); "disc" is the urgency u: inverse temperature λ g(τ)
        Q = naive_q("EXP", np.ones_like(disc), c, R, T, f)
        lam_t = lam[:, None] * urgency(disc, T)
        return _log_softmax(lam_t[:, :, None, None] * Q + bias_logits(bias, T)[None]).astype(dtype)
    Q = naive_q(model, disc, c, R, T, f, delta)
    return _log_softmax(lam[:, None, None, None] * Q + bias_logits(bias, T)[None]).astype(dtype)


def _qhs_log_policy(beta, c, lam, R, T, f, delta=None, bias=None):
    """Sophisticated β-δ, §6.3, with long-run factor δ (δ = 1 in v1):
    Q_τ = −cost + β δ W_{τ−1}(E+e), W_τ = Σ_e π_τ (−cost + δ W_{τ−1}(E+e))."""
    n = beta.size
    delta = np.ones(n) if delta is None else delta
    e_max = R.size - 1
    nxt = next_index(e_max)
    cost = _cost(c, f)
    bl = bias_logits(bias, T)
    out = np.empty((n, T, e_max + 1, N_ACTIONS))
    W = None
    for tau in range(T):
        if tau == 0:
            cont = np.broadcast_to(R[nxt], (n, e_max + 1, N_ACTIONS))
            Q = -cost + cont
            fut = cont
        else:
            cont = W[:, nxt]
            Q = -cost + (beta * delta)[:, None, None] * cont
            fut = delta[:, None, None] * cont
        lp = _log_softmax(lam[:, None, None] * Q + bl[tau][None])
        out[:, tau] = lp
        W = (np.exp(lp) * (-cost + fut)).sum(axis=-1)      # long-run value
    return out


def simulate(logpi: np.ndarray, H: np.ndarray, rng: np.random.Generator, e_max: int | None = None):
    """Simulate one window per row.

    logpi: [n, T, E+1, 4] (one policy per row) ; H: [n] window lengths (≤ T).
    Returns actions [n, max(H)] in chronological order (−1 padding after the window ends is NOT
    used: rows are left-aligned, entries beyond H are −1).
    """
    n, _, n_e, _ = logpi.shape
    e_max = n_e - 1 if e_max is None else e_max
    H = np.asarray(H)
    Hm = int(H.max())
    acts = np.full((n, Hm), -1, dtype=np.int8)
    E = np.zeros(n, dtype=np.int64)
    rows = np.arange(n)
    cum = np.cumsum(np.exp(logpi.astype(np.float64)), axis=-1)
    for d in range(Hm):
        tau = H - 1 - d
        active = tau >= 0
        if not active.any():
            break
        r = rows[active]
        u = rng.random(r.size)[:, None]
        a = (u > cum[r, tau[active], E[active]]).sum(axis=-1)
        a = np.minimum(a, N_ACTIONS - 1)
        acts[r, d] = a
        E[active] = np.minimum(E[active] + a, e_max)
    return acts
