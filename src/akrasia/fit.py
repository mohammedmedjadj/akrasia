"""Grid maximum likelihood with precomputed policy tables (CLAUDE.md §6.4, §6.6).

A trajectory contributes log π(e_t | τ_t, E_t) for each day. For a set of fitting units (e.g.
student-presentations) we build a sparse count matrix N[unit, state] over flattened states
(τ, E, e); the log-likelihood of every unit for every grid θ is then N @ table.reshape(n_θ, −1).T.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def flat_index(tau, E, a, e_max: int, n_actions: int = 4):
    return (np.asarray(tau) * (e_max + 1) + np.asarray(E)) * n_actions + np.asarray(a)


def trajectory_states(seq, e_max: int, cap_action: int = 3):
    """(τ, E_before, action) for each day of one window. ``seq`` is chronological.

    The likelihood uses the action category min(a, cap_action); the state E advances by the full
    amount (identical for OULAD where a ≤ 3).
    """
    a = np.asarray(seq, dtype=np.int64)
    H = a.size
    tau = np.arange(H - 1, -1, -1)
    E = np.minimum(np.concatenate([[0], np.cumsum(a)[:-1]]), e_max)
    return tau, E, np.minimum(a, cap_action)


def count_matrix(unit_ids: np.ndarray, seqs: list, n_units: int, T: int, e_max: int,
                 stop_at: int | None = None, min_tau=None) -> sp.csr_matrix:
    """Sparse [n_units, T*(E_max+1)*4] counts of visited (τ, E, e).

    stop_at: if given, days after cumulative effort reached this value are dropped (used for the
    Zhang & Ma environment, where nothing is left to do after completion).
    min_tau: optional per-sequence minimum τ kept (days with τ < min_tau are dropped, e.g. days after
    an early submission — prereg A7); states keep their true τ and cumulative effort.
    """
    rows, cols = [], []
    if min_tau is None:
        min_tau = [0] * len(seqs)
    for u, seq, mt in zip(unit_ids, seqs, min_tau):
        tau, E, a = trajectory_states(seq, e_max)
        keep = tau >= mt
        if stop_at is not None:
            keep &= E < stop_at
        tau, E, a = tau[keep], E[keep], a[keep]
        rows.append(np.full(tau.size, u, dtype=np.int64))
        cols.append(flat_index(tau, E, a, e_max))
    rows = np.concatenate(rows) if rows else np.zeros(0, np.int64)
    cols = np.concatenate(cols) if cols else np.zeros(0, np.int64)
    data = np.ones(rows.size, dtype=np.float32)
    m = sp.coo_matrix((data, (rows, cols)), shape=(n_units, T * (e_max + 1) * 4))
    return m.tocsr()


def loglik(counts: sp.csr_matrix, table: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """[n_units, n_θ] log-likelihoods (float64 accumulation in chunks of θ)."""
    n_theta = table.shape[0]
    flat = table.reshape(n_theta, -1)
    out = np.empty((counts.shape[0], n_theta), dtype=np.float64)
    for i in range(0, n_theta, chunk):
        out[:, i:i + chunk] = counts @ flat[i:i + chunk].T.astype(np.float64)
    return out


def n_days(counts: sp.csr_matrix) -> np.ndarray:
    return np.asarray(counts.sum(axis=1)).ravel()


def grid_mle(ll: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of the best θ per unit and its log-likelihood."""
    best = ll.argmax(axis=1)
    return best, ll[np.arange(ll.shape[0]), best]
