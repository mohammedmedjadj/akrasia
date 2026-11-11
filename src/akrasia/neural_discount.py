"""Experiment 5 — let the machine discover the discount function (CLAUDE.md §7).

Naive planner (as EXP/HYP/QHN) with a learned, monotone discount curve shared by all students of a
module: D(0) = 1, D(s) = exp(−Σ_{j≤s} softplus(w_j)) for s ≥ 1. Per-student f (start cost) and λ;
c fixed as in the parametric models. The max in the planner's backward recursion is replaced by a
soft-max with temperature t (annealed towards 0) so that the likelihood is differentiable.

All plans (one per τ) are computed in parallel: V[τ] starts at D(τ)·R and is updated for
s = T−1 … 1 only where s ≤ τ.
"""
from __future__ import annotations

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", False)
except ImportError:  # pragma: no cover - optional dependency
    jax = None


def discount_curve(w, T):
    """D(s), s = 0 … T−1, from unconstrained w (length T−1)."""
    return jnp.concatenate([jnp.ones(1), jnp.exp(-jnp.cumsum(jax.nn.softplus(w)))])[:T]


def log_policy_learned(w, log_f, log_lam, R, c, T, temp, bias=None):
    """log π [n, T, E, 4] for per-unit f, λ and the shared learned discount (optional weekday
    logit bias for working, length T, as in model v2)."""
    n = log_f.shape[0]
    n_e = R.shape[0]
    D = discount_curve(w, T)                                         # [T]
    nxt = jnp.minimum(jnp.arange(n_e)[:, None] + jnp.arange(4)[None, :], n_e - 1)
    a = jnp.arange(4.0)
    cost = c * a ** 2 + jnp.exp(log_f)[:, None] * (a > 0)            # [n, 4]
    V0 = D[:, None, None] * jnp.broadcast_to(R, (T, n, n_e))         # [τ, n, E]
    taus = jnp.arange(T)

    @jax.checkpoint
    def step(V, s):
        cand = -D[s] * cost[None, :, None, :] + V[:, :, nxt]          # [τ, n, E, 4]
        newV = temp * jax.nn.logsumexp(cand / temp, axis=-1)
        V = jnp.where((s <= taus)[:, None, None], newV, V)
        return V, None

    V, _ = jax.lax.scan(step, V0, jnp.arange(T - 1, 0, -1))
    Q = -cost[None, :, None, :] + V[:, :, nxt]                       # [τ, n, E, 4]; τ=0: V = D(0)R = R
    lam = jnp.exp(log_lam)[None, :, None, None]
    logits = lam * Q
    if bias is not None:
        bl = jnp.zeros((T, 1, 1, 4)).at[:, 0, 0, 1:].set(jnp.asarray(bias, dtype=jnp.float32)[:T, None])
        logits = logits + bl
    lp = jax.nn.log_softmax(logits, axis=-1)
    return jnp.transpose(lp, (1, 0, 2, 3))                           # [n, τ, E, 4]


def make_loss(counts_dense, R, c, T, n_e, bias=None):
    """Negative mean log-likelihood per day; counts_dense [n, T*E*4]."""
    counts = jnp.asarray(counts_dense)
    total = counts.sum()

    def loss(params, temp):
        lp = log_policy_learned(params["w"], params["log_f"], params["log_lam"], R, c, T, temp, bias)
        return -(counts * lp.reshape(lp.shape[0], -1)).sum() / total

    return loss


def fit(counts_fit: np.ndarray, R: np.ndarray, c: float, T: int, init: dict, temps=(0.03, 0.01, 0.003),
        maxiter: int = 150, bias=None) -> tuple[dict, list]:
    """L-BFGS (scipy) on the flattened parameters, warm-started across temperatures."""
    from scipy.optimize import minimize

    n_e = R.size
    loss = make_loss(counts_fit, jnp.asarray(R, dtype=jnp.float32), c, T, n_e, bias)
    shapes = {k: np.asarray(v).shape for k, v in init.items()}
    keys = list(init)

    def unflat(x):
        out, i = {}, 0
        for k in keys:
            m = int(np.prod(shapes[k]))
            out[k] = jnp.asarray(x[i:i + m].reshape(shapes[k]), dtype=jnp.float32)
            i += m
        return out

    x = np.concatenate([np.asarray(init[k], dtype=np.float64).ravel() for k in keys])
    history = []
    for t in temps:
        vg = jax.jit(jax.value_and_grad(lambda p: loss(p, t)))  # noqa: B023 (used within this iteration)

        def f(xx):
            v, g = vg(unflat(xx))  # noqa: B023 (used within this iteration)
            return float(v), np.concatenate([np.asarray(g[k], dtype=np.float64).ravel() for k in keys])

        r = minimize(f, x, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        x = r.x
        history.append({"temp": t, "loss": float(r.fun), "nit": int(r.nit), "success": bool(r.success)})
    return unflat(x), history


def heldout_ll(params: dict, counts_test: np.ndarray, R, c, T, temp=0.003, bias=None) -> np.ndarray:
    lp = log_policy_learned(params["w"], params["log_f"], params["log_lam"], jnp.asarray(R, dtype=jnp.float32),
                            c, T, temp, bias)
    return np.asarray((jnp.asarray(counts_test) * lp.reshape(lp.shape[0], -1)).sum(1))
