"""Self-experiment (N = 1) analysis (CLAUDE.md §3.3, §8.5).

worklog.csv columns: date (YYYY-MM-DD), task (ACT|DET|essay|other), minutes, deadline_date.
Each distinct (task, deadline_date) is one window ending on the deadline (at most 35 days, starting
the day after the previous deadline of the same task, or 35 days before). Daily minutes are
discretised into levels 0–3 with the tertiles of the person's own non-zero days (as for OULAD).
The four models are fitted with the population prior of the reference module (app/priors.npz).
Results stay private (written under data/self/private/, gitignored).
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
from scipy.special import logsumexp

from akrasia.agents import MODELS
from akrasia.demo import load_prior, loglik_grid

H_MAX = 35


def load_worklog(p) -> pl.DataFrame:
    df = pl.read_csv(p, try_parse_dates=True)
    need = {"date", "task", "minutes", "deadline_date"}
    if not need <= set(df.columns):
        raise ValueError(f"worklog needs columns {need}")
    return df


def windows(df: pl.DataFrame) -> list[dict]:
    out = []
    for task in sorted(df["task"].unique().to_list()):
        d = df.filter(pl.col("task") == task)
        deadlines = sorted(set(d["deadline_date"].to_list()))
        prev = None
        for dl in deadlines:
            start = dl - timedelta(days=H_MAX - 1)
            if prev is not None:
                start = max(start, prev + timedelta(days=1))
            days = [start + timedelta(days=i) for i in range((dl - start).days + 1)]
            mins = d.filter(pl.col("deadline_date") == dl).group_by("date").agg(pl.col("minutes").sum())
            m = dict(zip(mins["date"].to_list(), mins["minutes"].to_list()))
            out.append({"task": task, "deadline": dl, "minutes": [float(m.get(x, 0)) for x in days]})
            prev = dl
    return out


def to_levels(wins: list[dict]) -> list[list[int]]:
    nz = np.concatenate([np.array(w["minutes"]) for w in wins])
    nz = nz[nz > 0]
    q1, q2 = np.quantile(nz, [1 / 3, 2 / 3]) if nz.size else (1, 2)
    return [[0 if x <= 0 else 1 if x <= q1 else 2 if x <= q2 else 3 for x in w["minutes"]] for w in wins]


def fit_self(levels: list[list[int]], kappa: float, cfg: dict, priors_path) -> dict:
    res, log_ev = {}, {}
    for m in MODELS:
        ll = None
        for seq in levels:
            x, gr = loglik_grid(m, seq, kappa, cfg)
            ll = x if ll is None else ll + x
        prior = load_prior(priors_path, m)
        if prior is None or prior.size != ll.size:
            prior = np.full(ll.size, 1 / ll.size)
        lp = ll + np.log(np.maximum(prior, 1e-300))
        log_ev[m] = float(logsumexp(lp))
        post = np.exp(lp - log_ev[m])
        res[m] = {"post_mean_disc": float(post @ gr["disc"]), "post_mean_f": float(post @ gr["f"]),
                  "post_mean_lam": float(np.exp(post @ np.log(gr["lam"])))}
    lev = np.array([log_ev[m] for m in MODELS])
    p = np.exp(lev - logsumexp(lev))
    for m, v in zip(MODELS, p):
        res[m]["model_prob"] = float(v)
    return res
