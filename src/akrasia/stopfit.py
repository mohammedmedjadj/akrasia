"""Fitting machinery for the submission-choice agents (model v3 candidate; akrasia.stopping).

Observed days of a window: from its first day to the submission day included, if the student
submitted on time within the window; otherwise to the deadline day (late or no submission: censored,
the forced submission at τ = 0 only contributes the effort choice). Action index a = 2·min(e, 3) + s,
with s = 1 on the submission day of on-time submitters and on the deadline day of censored windows.
The same days are kept as in the v2 submission-aware robustness fit (prereg A7), so v2 and v3 can be
compared on identical effort observations.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from akrasia.agents import reward_saturating
from akrasia.policy_tables import axis_values
from akrasia.stopping import N_ACT, log_policy_stop

KEYS = ("disc", "delta", "c", "f", "lam", "h", "lam_s", "omega")
DEFAULTS = {"delta": 1.0, "omega": 0.0}


def grid_stop(model: str, cfg3: dict) -> dict:
    """Flattened grid; c is fixed at cfg3["c"] unless the model's grid lists it (control A11)."""
    g = cfg3["grid"][model]
    defaults = {**DEFAULTS, "c": cfg3["c"]}
    axes = [axis_values(g[k]) if k in g else np.array([defaults.get(k, 1.0)]) for k in KEYS]
    mesh = np.meshgrid(*axes, indexing="ij")
    out = {k: m.ravel() for k, m in zip(KEYS, mesh)}
    out["axes"] = axes
    return out


def background_levels(t_fit, T: int) -> np.ndarray:
    """[T, 4] background distribution of daily effort levels by τ mod 7, from the days after an early
    submission in the given (fitting) windows (prereg A10); add-half smoothing."""
    cnt = np.full((7, 4), 0.5)
    for seq, rel, sub, H in zip(t_fit["effort"].to_list(), t_fit["submission_rel_deadline"].to_list(),
                                t_fit["submitted"].to_list(), t_fit["H"].to_list()):
        if not sub or rel is None or rel >= 0 or -rel > H - 1:
            continue
        a = np.minimum(np.asarray(seq[H + rel:], dtype=np.int64), 3)       # days after the submission day
        tau = np.arange(a.size - 1, -1, -1)
        np.add.at(cnt, (tau % 7, a), 1)
    p = cnt / cnt.sum(1, keepdims=True)
    return p[np.arange(T) % 7]


def table_stop(model: str, kappa: float, cfg3: dict, bias=None, chunk: int = 800, background=None
               ) -> tuple[np.ndarray, np.ndarray, dict]:
    """(joint log π [n_θ, T, E+1, 8], effort-marginal log π [n_θ, T, E+1, 4], grid), float32."""
    gr = grid_stop(model, cfg3)
    T, e_max = cfg3["t_max"], cfg3["e_max"]
    R = reward_saturating(np.arange(e_max + 1), kappa)
    n = gr["disc"].size
    joint = np.empty((n, T, e_max + 1, N_ACT), dtype=np.float32)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        joint[sl] = log_policy_stop(model, gr["disc"][sl], gr["c"][sl], gr["lam"][sl], R, T, f=gr["f"][sl],
                                    delta=gr["delta"][sl], h=gr["h"][sl], lam_s=gr["lam_s"][sl], bias=bias,
                                    plan=cfg3.get("plan", "max"),
                                    omega=gr["omega"][sl] if background is not None else None, background=background)
    marg = np.logaddexp(joint[..., 0::2], joint[..., 1::2]).astype(np.float32)
    return joint, marg, gr


def loglik_stream(model: str, kappa: float, cfg3: dict, mats: list, bias=None, chunk: int = 800, background=None
                  ) -> tuple[list[np.ndarray], dict]:
    """Log-likelihoods [n_units, n_θ] (float32) for grids whose table does not fit in memory: the policy is
    computed by chunks of θ and multiplied at once with each count matrix. ``mats``: list of (sparse counts,
    "joint" | "effort"). Same numbers as ``fit.loglik`` on ``table_stop`` up to float32 rounding (unit test)."""
    gr = grid_stop(model, cfg3)
    T, e_max = cfg3["t_max"], cfg3["e_max"]
    R = reward_saturating(np.arange(e_max + 1), kappa)
    n = gr["disc"].size
    out = [np.empty((m.shape[0], n), dtype=np.float32) for m, _ in mats]
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        joint = log_policy_stop(model, gr["disc"][sl], gr["c"][sl], gr["lam"][sl], R, T, f=gr["f"][sl],
                                delta=gr["delta"][sl], h=gr["h"][sl], lam_s=gr["lam_s"][sl], bias=bias,
                                plan=cfg3.get("plan", "max"),
                                omega=gr["omega"][sl] if background is not None else None, background=background)
        marg = np.logaddexp(joint[..., 0::2], joint[..., 1::2]).astype(np.float32)
        tabs = {"joint": joint.reshape(joint.shape[0], -1).astype(np.float64),
                "effort": marg.reshape(marg.shape[0], -1).astype(np.float64)}
        for o, (m, kind) in zip(out, mats):
            o[:, sl] = m @ tabs[kind].T
    return out, gr


def observed_days(seq, rel, submitted, H):
    """(effort list, submit flag of the last observed day) for one window, or None if the student
    submitted before the window started."""
    a = np.asarray(seq, dtype=np.int64)
    if submitted and rel is not None and rel <= 0:
        s_idx = H - 1 + int(rel)
        if s_idx < 0:
            return None
        return a[: s_idx + 1], True
    return a, False


def count_matrices(unit_ids, seqs, rels, subs, Hs, n_units: int, T: int, e_max: int):
    """Sparse counts for the joint (8 actions) and effort-marginal (4 actions) tables."""
    rj, cj, rm, cm = [], [], [], []
    for u, seq, rel, sb, H in zip(unit_ids, seqs, rels, subs, Hs):
        od = observed_days(seq, rel, sb, H)
        if od is None:
            continue
        a, _ = od
        n = a.size
        tau = np.arange(H - 1, H - 1 - n, -1)
        E = np.minimum(np.concatenate([[0], np.cumsum(a)[:-1]]), e_max)
        e = np.minimum(a, 3)
        s = np.zeros(n, dtype=np.int64)
        s[-1] = 1                               # submission day, or forced submission on the deadline day
        rj.append(np.full(n, u))
        cj.append((tau * (e_max + 1) + E) * N_ACT + 2 * e + s)
        rm.append(np.full(n, u))
        cm.append((tau * (e_max + 1) + E) * 4 + e)

    def mk(r, c, k):
        r = np.concatenate(r) if r else np.zeros(0, np.int64)
        c = np.concatenate(c) if c else np.zeros(0, np.int64)
        return sp.coo_matrix((np.ones(r.size, np.float32), (r, c)), shape=(n_units, T * (e_max + 1) * k)).tocsr()
    return mk(rj, cj, N_ACT), mk(rm, cm, 4)
