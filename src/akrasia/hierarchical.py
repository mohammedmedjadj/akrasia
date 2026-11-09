"""Hierarchical model, empirical-Bayes version on the parameter grid (CLAUDE.md §10).

For one module and one model, student parameters θ_i are drawn from a module-level population
distribution π over the grid (non-parametric, estimated by EM = NPMLE):

    p(θ_i = θ_j) = π_j,      π ← mean_i posterior_i,   posterior_i ∝ π · exp(LL_i).

Student estimates are posterior means (shrunk towards the module population). Held-out evaluation
uses the posterior predictive: log Σ_j post_i(θ_j | fit windows) exp(LL_test_i(θ_j)).
A full NumPyro version with parametric hyper-priors is left for later (DECISIONS.md D-027).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def npmle(ll: np.ndarray, n_iter: int = 300, tol: float = 1e-6) -> tuple[np.ndarray, list[float]]:
    """EM for the population weights π over grid points. ll: [n_units, n_θ]. Returns π, history.

    Likelihoods are exponentiated once relative to each unit's maximum (L_i = exp(ll_i − max ll_i)),
    so each EM step is two matrix-vector products: d = L π, π ← π ⊙ (Lᵀ (1/d)) / n.
    """
    n, k = ll.shape
    mx = ll.max(axis=1, keepdims=True)
    L = ll - mx                                   # one [n, k] copy, exponentiated in place (memory)
    np.exp(L, out=L)
    pi = np.full(k, 1.0 / k)
    hist = []
    for _ in range(n_iter):
        d = L @ pi
        hist.append(float(np.log(d).sum() + mx.sum()))
        new = pi * (L.T @ (1.0 / d)) / n
        if np.max(np.abs(new - pi)) < tol:
            pi = new
            break
        pi = new
    return pi / pi.sum(), hist


ROWS = 1000   # units per block: the row-wise operations below are exact by block and bound the temporaries


def posterior(ll: np.ndarray, pi: np.ndarray) -> np.ndarray:
    lp = np.log(np.maximum(pi, 1e-300))[None, :]
    out = np.empty(ll.shape, dtype=np.float64)
    for i in range(0, ll.shape[0], ROWS):
        a = ll[i:i + ROWS] + lp
        out[i:i + ROWS] = np.exp(a - logsumexp(a, axis=1, keepdims=True))
    return out


def posterior_predictive_ll(ll_fit: np.ndarray, ll_test: np.ndarray, pi: np.ndarray) -> np.ndarray:
    lp = np.log(np.maximum(pi, 1e-300))[None, :]
    out = np.empty(ll_fit.shape[0], dtype=np.float64)
    for i in range(0, ll_fit.shape[0], ROWS):
        a = ll_fit[i:i + ROWS] + lp
        log_post = a - logsumexp(a, axis=1, keepdims=True)
        out[i:i + ROWS] = logsumexp(log_post + ll_test[i:i + ROWS], axis=1)
    return out


def expected_effort_by_tau(counts_state, table: np.ndarray, weights: np.ndarray, T: int, n_e: int) -> np.ndarray:
    """One-step-ahead predicted effort summed per τ.

    counts_state: sparse [n_units, T*n_e] visits of (τ, E); weights: [n_units, n_θ] (posterior or
    one-hot MLE). Returns [T] = Σ_units Σ_E N(τ,E) · E_post[e | τ, E].
    """
    X = (np.exp(table.astype(np.float64)) * np.arange(4)).sum(-1).reshape(table.shape[0], -1)   # [n_θ, T*n_e]
    out = np.zeros(T * n_e)
    for i in range(0, counts_state.shape[0], 500):
        W = weights[i:i + 500]
        pred = W @ X                                                     # [b, T*n_e]
        out += np.asarray(counts_state[i:i + 500].multiply(pred).sum(0)).ravel()
    return out.reshape(T, n_e).sum(1)
