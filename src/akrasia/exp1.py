"""Experiment 1 — the last-minute rush (descriptive, CLAUDE.md §5.3)."""
from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def effort_matrix(traj: pl.DataFrame, h_max: int) -> np.ndarray:
    """[n_pairs, h_max] effort levels indexed by tau (column 0 = deadline day); NaN outside window."""
    n = traj.height
    out = np.full((n, h_max), np.nan, dtype=np.float32)
    for i, seq in enumerate(traj["effort"].to_list()):
        a = np.asarray(seq, dtype=np.float32)[::-1]  # reverse: index = tau
        out[i, : len(a)] = a
    return out


def mean_by_tau(traj: pl.DataFrame, h_max: int, n_boot: int = 1000, seed: int = 0) -> pl.DataFrame:
    """Mean effort level per module and tau with a 95 % CI from a student-cluster bootstrap
    (students resampled with Poisson(1) weights, so windows of the same student stay together)."""
    E = effort_matrix(traj, h_max)
    modules = traj["code_module"].to_numpy()
    unit = (traj["code_presentation"] + "_" + traj["id_student"].cast(pl.Utf8)).to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for m in sorted(set(modules)):
        X = E[modules == m]
        u_ids, inv = np.unique(unit[modules == m], return_inverse=True)
        S = np.zeros((u_ids.size, h_max))
        N = np.zeros((u_ids.size, h_max))
        np.add.at(S, inv, np.nan_to_num(X))
        np.add.at(N, inv, ~np.isnan(X))
        mu = S.sum(0) / np.maximum(N.sum(0), 1)
        W = rng.poisson(1.0, size=(n_boot, u_ids.size)).astype(np.float64)
        boot = (W @ S) / np.maximum(W @ N, 1)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        n = N.sum(0)
        for tau in range(h_max):
            if n[tau] > 0:
                rows.append((m, tau, int(n[tau]), float(mu[tau]), float(lo[tau]), float(hi[tau])))
    return pl.DataFrame(rows, schema=["code_module", "tau", "n", "mean", "ci_low", "ci_high"], orient="row")


def last_days_share(traj: pl.DataFrame, last_days: int) -> pl.DataFrame:
    """Share of total window effort spent in the last `last_days` days, by module.

    Reports (i) ratio of sums over all pairs, (ii) mean of per-pair shares among pairs with effort > 0,
    (iii) the uniform-effort baseline mean(last_days / H), for both effort levels and raw clicks.
    """
    def last(col):
        return pl.col(col).list.tail(last_days).list.sum()

    df = traj.with_columns(
        last_effort=last("effort").cast(pl.Float64),
        last_clicks=last("clicks").cast(pl.Float64),
        baseline=last_days / pl.col("H").cast(pl.Float64),
    )
    def summarize(g):
        return g.agg(
            n_pairs=pl.len(),
            share_effort_ratio_of_sums=pl.col("last_effort").sum() / pl.col("total_effort").sum(),
            share_effort_mean_per_pair=(pl.col("last_effort") / pl.col("total_effort"))
            .filter(pl.col("total_effort") > 0).mean(),
            share_clicks_ratio_of_sums=pl.col("last_clicks").sum() / pl.col("total_clicks").sum(),
            uniform_baseline=pl.col("baseline").mean(),
        )
    per_module = summarize(df.group_by("code_module")).sort("code_module")
    overall = summarize(df.with_columns(code_module=pl.lit("ALL")).group_by("code_module"))
    return pl.concat([per_module, overall])


def normalized_cumulative(traj: pl.DataFrame, n_points: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative effort / total effort, sampled at relative times k/n_points (k = 1..n_points).

    Only pairs with total effort > 0. Returns (curves [n, n_points], row indices into traj).
    """
    idx = np.flatnonzero(traj["total_effort"].to_numpy() > 0)
    seqs = traj["effort"].to_list()
    grid = np.arange(1, n_points + 1) / n_points
    out = np.empty((len(idx), n_points), dtype=np.float32)
    for r, i in enumerate(idx):
        e = np.asarray(seqs[i], dtype=np.float64)
        cum = np.cumsum(e) / e.sum()
        H = len(e)
        # day d (1-based) covers relative time d/H; take the cumulative value at the last day <= t*H
        day = np.clip(np.ceil(grid * H - 1e-9).astype(int), 1, H)
        out[r] = cum[day - 1]
    return out, idx


def choose_k(X: np.ndarray, k_range: tuple[int, int], sample: int, seed: int) -> dict[int, float]:
    rng = np.random.default_rng(seed)
    sub = X[rng.choice(len(X), size=min(sample, len(X)), replace=False)]
    scores = {}
    for k in range(k_range[0], k_range[1] + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(sub)
        scores[k] = float(silhouette_score(sub, km.labels_, sample_size=min(10000, len(sub)), random_state=seed))
    return scores


def cluster(X: np.ndarray, k: int, seed: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
