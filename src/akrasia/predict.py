"""Experiment 3 — do three interpretable parameters rival a black box? (CLAUDE.md §7)

No leakage: only assessment windows whose deadline is before the cutoff day are used, and only
students still registered at the cutoff. Labels: final_result ∈ {Withdrawn, Fail} → 1.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from akrasia.compare import units_for_module
from akrasia.fit import count_matrix, grid_mle, loglik
from akrasia.policy_tables import table

KEYS = ["code_module", "code_presentation", "id_student"]


def eligible_windows(traj: pl.DataFrame, cutoff: int) -> pl.DataFrame:
    t = traj.filter(pl.col("deadline") < cutoff)
    return t.filter(pl.col("date_unregistration").is_null() | (pl.col("date_unregistration") > cutoff))


def fit_pre_cutoff(t: pl.DataFrame, model: str, cfg: dict) -> pl.DataFrame:
    """Fit one model per student-presentation on pre-cutoff windows only.

    κ_m and the weekday bias are computed from the same pre-cutoff windows (no post-cutoff
    information). Model v2: features are empirical-Bayes posterior means (population distribution
    estimated by EM on the pre-cutoff behaviour of all eligible students — unsupervised, no labels).
    """
    from akrasia.hierarchical import npmle, posterior
    from akrasia.policy_tables import param_name
    from akrasia.recovery import transform
    from akrasia.weekday import weekday_bias

    out = []
    for m in sorted(t["code_module"].unique().to_list()):
        sub = t.filter(pl.col("code_module") == m)
        kappa = float(sub["total_effort"].median())     # pre-cutoff windows only
        tt, units = units_for_module(sub)
        bias = weekday_bias(tt.drop("split"), cfg["t_max"]) if cfg.get("weekday_bias") else None
        N = count_matrix(tt["unit"].to_numpy(), tt["effort"].to_list(), units.height, cfg["t_max"], cfg["e_max"])
        tab, gr = table(model, kappa, cfg, bias=bias)
        ll = loglik(N, tab)
        del tab
        best, llb = grid_mle(ll)
        pi, _ = npmle(ll)
        post = posterior(ll, pi)
        kind = cfg["grid"][param_name(model, "disc")]["kind"]
        out.append(units.select(KEYS).with_columns(
            p_disc=gr["disc"][best], p_f=gr["f"][best], p_lam=gr["lam"][best], p_delta=gr["delta"][best],
            p_ll_per_day=llb / np.asarray(N.sum(1)).ravel(),
            eb_disc_tr=post @ transform(gr["disc"], kind), eb_log_f=post @ np.log(gr["f"] + 1e-3),
            eb_log_lam=post @ np.log(gr["lam"]), eb_delta=post @ gr["delta"]))
        del ll, post
    return pl.concat(out)


def raw_features(t: pl.DataFrame, cutoff: int) -> pl.DataFrame:
    """Black-box features from the same windows: weekly effort sums, last-3-days share, lateness,
    active days, and window-level totals. Submission features use only submissions made before the cutoff."""
    ex = t.select(KEYS + ["start", "effort"]).with_columns(day=pl.int_ranges(pl.col("start"), pl.col("start") + pl.col("effort").list.len())).explode("effort", "day")
    ex = ex.with_columns(week=(pl.col("day") // 7).cast(pl.Int32))
    n_weeks = (cutoff + 6) // 7
    weekly = ex.group_by(KEYS + ["week"]).agg(pl.col("effort").cast(pl.Int32).sum().alias("e")).pivot(
        on="week", index=KEYS, values="e")
    weekly = weekly.rename({str(w): f"week_{w:02d}" for w in range(n_weeks) if str(w) in weekly.columns})
    # deterministic column order (pivot order follows the data and is not stable across runs)
    weekly = weekly.select(KEYS + sorted(c for c in weekly.columns if c not in KEYS))
    # submissions are known only if made before the cutoff day (a later submission is unknown at the cutoff;
    # review item 75, DECISIONS D-073)
    known = pl.col("submitted") & ((pl.col("deadline") + pl.col("submission_rel_deadline")) < cutoff)
    t = t.with_columns(sub_known=known,
                       rel_known=pl.when(known).then(pl.col("submission_rel_deadline")).otherwise(None))
    agg = t.group_by(KEYS).agg(
        n_windows=pl.len(),
        total_effort=pl.col("total_effort").sum(),
        total_clicks=pl.col("total_clicks").sum(),
        active_days=pl.col("effort").list.eval((pl.element() > 0).sum()).list.first().sum(),
        n_days=pl.col("H").sum(),
        last3_share=(pl.col("effort").list.tail(3).list.sum() / pl.col("total_effort").clip(1)).mean(),
        mean_lateness=pl.col("rel_known").mean(),
        share_not_submitted=(~pl.col("sub_known")).mean(),
    ).with_columns(active_share=pl.col("active_days") / pl.col("n_days"))
    return agg.join(weekly, on=KEYS, how="left").fill_null(0)


def labels(info: pl.DataFrame, positive: list[str]) -> pl.DataFrame:
    return info.select(KEYS + ["final_result"]).with_columns(y=pl.col("final_result").is_in(positive).cast(pl.Int8))


def cv_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str, cfg: dict) -> list[float]:
    import lightgbm as lgb
    aucs = []
    for tr, te in GroupKFold(n_splits=cfg["n_folds"]).split(X, y, groups):
        if kind == "logistic":
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        else:
            clf = lgb.LGBMClassifier(random_state=cfg["seed"], **cfg["lightgbm"])
        clf.fit(X[tr], y[tr])
        aucs.append(float(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1])))
    return aucs
