"""Weekly rhythm of study activity (DECISIONS.md D-038).

Within a module presentation all deadlines fall on the same weekday (124 of 125 windows), so the
weekday of a day is determined by τ mod 7. The weekly rhythm is a module-level logit bias for
working, b(r) for r = τ mod 7, estimated like κ_m from data (not fitted per student):

    b(r) = logit P(active | τ mod 7 = r) − logit P(active),

using only fitting windows (no information from test windows) and only days with τ ≥ 7, so that
the deadline rush does not leak into the weekday profile.
"""
from __future__ import annotations

import numpy as np
import polars as pl


def weekday_bias(traj: pl.DataFrame, T: int, min_tau: int = 7, split_col: str | None = "split") -> np.ndarray:
    """Per-day logit bias b[τ] = b(τ mod 7), τ = 0 … T−1, for one module.

    If ``split_col`` is present in ``traj``, only rows with split == "fit" are used.
    """
    t = traj
    if split_col and split_col in t.columns:
        t = t.filter(pl.col(split_col) == "fit")
    act = np.zeros(7)
    tot = np.zeros(7)
    for seq in t["effort"].to_list():
        a = np.asarray(seq) > 0
        H = a.size
        tau = np.arange(H - 1, -1, -1)
        keep = tau >= min_tau
        np.add.at(act, tau[keep] % 7, a[keep])
        np.add.at(tot, tau[keep] % 7, 1)
    p = (act + 0.5) / (tot + 1.0)
    pbar = (act.sum() + 0.5) / (tot.sum() + 1.0)
    logit = lambda x: np.log(x / (1 - x))  # noqa: E731
    b7 = logit(p) - logit(pbar)
    return b7[np.arange(T) % 7]
