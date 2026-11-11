"""Fitting all students and comparing models (CLAUDE.md §6.6, Experiment 2)."""
from __future__ import annotations

import numpy as np
import polars as pl

from akrasia.agents import DISC_NAME, MODELS
from akrasia.fit import count_matrix, grid_mle, loglik, n_days
from akrasia.policy_tables import table


def units_for_module(traj: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Assign unit ids (student-presentation) and the within-unit window rank.

    Returns (traj with columns unit, rank, split) and the unit table.
    rank 0, 2, 4, … ("odd-indexed": 1st, 3rd, …) → fit; rank 1, 3, … → test (§7, Experiment 2).
    """
    t = traj.sort("code_presentation", "id_student", "deadline")
    units = t.select("code_module", "code_presentation", "id_student").unique(maintain_order=True)
    units = units.with_row_index("unit")
    t = t.join(units, on=["code_module", "code_presentation", "id_student"])
    t = t.with_columns(rank=pl.col("deadline").rank("ordinal").over("unit") - 1)
    t = t.with_columns(split=pl.when(pl.col("rank") % 2 == 0).then(pl.lit("fit")).otherwise(pl.lit("test")))
    n_w = t.group_by("unit").len().rename({"len": "n_windows"})
    units = units.join(n_w, on="unit").sort("unit")
    return t, units


def fit_module(traj: pl.DataFrame, kappa: float, cfg: dict, models=MODELS, cache_dir=None, module="",
               bias=None, eb: bool = True, priors: dict | None = None) -> pl.DataFrame:
    """Fit all models for one module. Returns one row per (unit, model).

    Grid MLE (fit windows → held-out test windows; full data) and, if ``eb``, the empirical-Bayes
    hierarchical model (v2 primary): population distribution on the grid estimated by EM on fit
    windows → posterior predictive held-out log-likelihood; and on all windows → posterior means.
    ``priors`` (dict) receives the full-data population weights per model (for the demo).
    """
    from akrasia.hierarchical import npmle, posterior, posterior_predictive_ll
    from akrasia.policy_tables import param_name
    from akrasia.recovery import transform

    t, units = units_for_module(traj)
    n_units = units.height
    T, e_max = cfg["t_max"], cfg["e_max"]
    split = {}
    for s in ("fit", "test"):
        sub = t.filter(pl.col("split") == s)
        mt = sub["min_tau"].to_list() if "min_tau" in sub.columns else None
        split[s] = count_matrix(sub["unit"].to_numpy(), sub["effort"].to_list(), n_units, T, e_max, min_tau=mt)
    days_fit, days_test = n_days(split["fit"]), n_days(split["test"])
    idx = np.arange(n_units)
    rows = []
    for m in models:
        tab, gr = table(m, kappa, cfg, bias=bias)
        ll_fit = loglik(split["fit"], tab)
        ll_test = loglik(split["test"], tab)
        del tab
        best_fit, llf = grid_mle(ll_fit)
        held = ll_test[idx, best_fit]
        cols = {}
        if eb:
            pi_fit, _ = npmle(ll_fit)
            cols["eb_ll_test"] = posterior_predictive_ll(ll_fit, ll_test, pi_fit)
        ll_full = ll_fit + ll_test
        del ll_fit, ll_test
        best_full, llfull = grid_mle(ll_full)
        if eb:
            pi, _ = npmle(ll_full)
            post = posterior(ll_full, pi)
            kind = cfg["grid"][param_name(m, "disc")]["kind"]
            cols.update(
                eb_disc=post @ gr["disc"],
                eb_disc_sd=np.sqrt(np.maximum(post @ gr["disc"] ** 2 - (post @ gr["disc"]) ** 2, 0)),
                eb_disc_tr=post @ transform(gr["disc"], kind),
                eb_f=post @ gr["f"], eb_log_f=post @ np.log(gr["f"] + 1e-3),
                eb_delta=post @ gr["delta"], eb_log_lam=post @ np.log(gr["lam"]),
                eb_map_theta=post.argmax(1))
            if priors is not None:
                priors[f"{module}_{m}"] = pi.astype(np.float32)
            del post
        if cache_dir is not None:
            np.save(cache_dir / f"ll_full_{module}_{m}.npy", ll_full.astype(np.float32))
        del ll_full
        df = units.with_columns(
            model=pl.lit(m),
            disc_name=pl.lit(DISC_NAME[m]),
            kappa=pl.lit(kappa),
            days_fit=days_fit, days_test=days_test,
            fit_theta=best_fit, fit_disc=gr["disc"][best_fit], fit_c=gr["c"][best_fit],
            fit_f=gr["f"][best_fit], fit_delta=gr["delta"][best_fit], fit_lam=gr["lam"][best_fit],
            ll_fit=llf, ll_test=held,
            full_theta=best_full, full_disc=gr["disc"][best_full], full_c=gr["c"][best_full],
            full_f=gr["f"][best_full], full_delta=gr["delta"][best_full], full_lam=gr["lam"][best_full],
            ll_full=llfull, **cols,
        )
        rows.append(df)
    return pl.concat(rows)


def winners(fits: pl.DataFrame) -> pl.DataFrame:
    """Per unit with ≥ 2 windows: held-out LL per day of each model and the winning model.

    Ties (< 1e-9) are split equally (weights).
    """
    f = fits.filter(pl.col("n_windows") >= 2).with_columns(
        ll_test_per_day=pl.col("ll_test") / pl.col("days_test"))
    wide = f.pivot(on="model", index=["code_module", "code_presentation", "id_student", "unit"],
                   values="ll_test_per_day")
    M = wide.select(list(MODELS)).to_numpy()
    best = M.max(axis=1, keepdims=True)
    tie = np.abs(M - best) < 1e-9
    w = tie / tie.sum(axis=1, keepdims=True)
    out = wide.with_columns([pl.Series(f"w_{m}", w[:, j]) for j, m in enumerate(MODELS)])
    return out.with_columns(winner=pl.Series([MODELS[j] for j in M.argmax(axis=1)]))


def bootstrap_shares(w: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """w: [n_units, n_models] winner weights -> bootstrap shares [n_boot, n_models]."""
    n = w.shape[0]
    out = np.empty((n_boot, w.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        out[b] = w[idx].mean(axis=0)
    return out


def multinomial_baseline(traj: pl.DataFrame, alpha: float = 0.5) -> pl.DataFrame:
    """Reference model: per unit, constant probabilities of effort levels 0–3 (3 free parameters),
    estimated on fit windows with add-α smoothing, scored on test windows."""
    t, units = units_for_module(traj) if traj["code_module"].n_unique() == 1 else (None, None)
    if t is None:
        return pl.concat([multinomial_baseline(traj.filter(pl.col("code_module") == m), alpha)
                          for m in sorted(traj["code_module"].unique().to_list())])
    ex = t.select("unit", "split", "effort").explode("effort")
    cnt = ex.group_by("unit", "split", "effort").len()
    n_units = units.height
    C = {s: np.zeros((n_units, 4)) for s in ("fit", "test")}
    for s in ("fit", "test"):
        c = cnt.filter(pl.col("split") == s)
        np.add.at(C[s], (c["unit"].to_numpy(), c["effort"].to_numpy().astype(int)), c["len"].to_numpy())
    p = (C["fit"] + alpha) / (C["fit"].sum(1, keepdims=True) + 4 * alpha)
    ll_test = (C["test"] * np.log(p)).sum(1)
    return units.with_columns(model=pl.lit("BASE"), ll_test=ll_test, days_test=C["test"].sum(1))


def multinomial_baseline_eb(traj: pl.DataFrame) -> pl.DataFrame:
    """Hierarchical reference model: per-unit constant level probabilities with a module-level
    Dirichlet prior (α fitted by maximum marginal likelihood on fit windows); held-out score uses
    the posterior predictive (n_fit + α) / (N_fit + Σα). Same pooling advantage as the
    empirical-Bayes agents."""
    from scipy.optimize import minimize
    from scipy.special import gammaln

    out = []
    for mod in sorted(traj["code_module"].unique().to_list()):
        t, units = units_for_module(traj.filter(pl.col("code_module") == mod))
        ex = t.select("unit", "split", "effort").explode("effort")
        cnt = ex.group_by("unit", "split", "effort").len()
        C = {s: np.zeros((units.height, 4)) for s in ("fit", "test")}
        for s in ("fit", "test"):
            c = cnt.filter(pl.col("split") == s)
            np.add.at(C[s], (c["unit"].to_numpy(), c["effort"].to_numpy().astype(int)), c["len"].to_numpy())
        F = C["fit"]

        def nll(la):
            a = np.exp(la)
            A = a.sum()
            return -(gammaln(A) - gammaln(F.sum(1) + A) + (gammaln(F + a) - gammaln(a)).sum(1)).sum()  # noqa: B023 (used within this iteration)

        a = np.exp(minimize(nll, np.zeros(4), method="L-BFGS-B").x)
        p = (F + a) / (F.sum(1, keepdims=True) + a.sum())
        out.append(units.with_columns(model=pl.lit("BASE_EB"), ll_test=(C["test"] * np.log(p)).sum(1),
                                      days_test=C["test"].sum(1), alpha=pl.lit(str(np.round(a, 3).tolist()))))
    return pl.concat(out)
