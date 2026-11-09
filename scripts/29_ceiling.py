"""Step 29: predictive ceiling for daily effort (prereg A8 point 6). Exploratory benchmark.

How much of the predictable structure of daily effort do the agents capture? A flexible
gradient-boosting classifier (LightGBM, 4 classes) predicts each test-window day's effort level from:
  state  — τ, τ mod 7, cumulative effort before the day / κ_m, window length H, day index (the
           information the agents use, plus H);
  person — summaries of the student's FIT windows only: mean effort level, share of active days,
           share of window effort in the last 3 days, number of fit windows;
  lags   — (ceiling B only) effort on the previous 1 and 2 days (information the agents do not use).
Training and evaluation use the TEST windows with 5-fold cross-validation grouped by student
(GroupKFold): the model is trained on other students' test windows and evaluated on held-out
students' test windows, with person features from each student's own fit windows — the same
information split as the agents' empirical-Bayes held-out prediction.
Compared, on the same units and days, with the best agent (EB, results/fits.parquet) and the pooled
constant baseline (EB multinomial, Exp 2). Output: results/ceiling.json.
"""
import json

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.model_selection import GroupKFold

from akrasia.compare import multinomial_baseline_eb, units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json

KEYS = ["code_module", "code_presentation", "id_student"]


def day_rows(t: pl.DataFrame, kappa: float) -> dict:
    """Day-level arrays for the test windows of one module."""
    cols = {k: [] for k in ("unit", "tau", "wd", "E_rel", "H", "d", "lag1", "lag2", "y")}
    for u, seq in zip(t["unit"].to_list(), t["effort"].to_list()):
        a = np.asarray(seq, dtype=np.int64)
        H = a.size
        tau = np.arange(H - 1, -1, -1)
        E = np.concatenate([[0], np.cumsum(a)[:-1]])
        cols["unit"].append(np.full(H, u))
        cols["tau"].append(tau)
        cols["wd"].append(tau % 7)
        cols["E_rel"].append(E / kappa)
        cols["H"].append(np.full(H, H))
        cols["d"].append(np.arange(H))
        cols["lag1"].append(np.concatenate([[-1], a[:-1]]))
        cols["lag2"].append(np.concatenate([[-1, -1], a[:-2]])[:H])
        cols["y"].append(np.minimum(a, 3))
    return {k: np.concatenate(v) for k, v in cols.items()}


if __name__ == "__main__":
    cfg = load_config("models")
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    rows, unit_tabs = [], []
    offset = 0
    for mod in sorted(traj["code_module"].unique().to_list()):
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        t, units = units_for_module(sub)
        fitw = t.filter(pl.col("split") == "fit").with_columns(
            lvl=pl.col("effort").list.mean(),
            act=pl.col("effort").list.eval(pl.element() > 0).list.mean(),
            l3=pl.when(pl.col("total_effort") > 0).then(pl.col("effort").list.tail(3).list.sum() / pl.col("total_effort")))
        person = fitw.group_by("unit").agg(pl.col("lvl").mean().alias("p_level"), pl.col("act").mean().alias("p_active"),
                                           pl.col("l3").mean().alias("p_last3"), pl.len().alias("p_nfit"))
        test = t.filter(pl.col("split") == "test")
        if test.height == 0:
            continue
        r = day_rows(test, kappa)
        pf = units.select("unit").join(person, on="unit", how="left").sort("unit")
        for c in ("p_level", "p_active", "p_last3", "p_nfit"):
            r[c] = pf[c].to_numpy().astype(float)[r["unit"]]
        r["module"] = np.full(r["y"].size, sorted(traj["code_module"].unique().to_list()).index(mod))
        r["gunit"] = r["unit"] + offset
        offset += units.height
        rows.append(r)
        unit_tabs.append(units.with_columns(gunit=pl.col("unit") + (offset - units.height)))
    D = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    units_all = pl.concat(unit_tabs)
    feats = {"A_state_person": ["tau", "wd", "E_rel", "H", "d", "p_level", "p_active", "p_last3", "p_nfit", "module"],
             "B_plus_lags": ["tau", "wd", "E_rel", "H", "d", "p_level", "p_active", "p_last3", "p_nfit", "module",
                             "lag1", "lag2"]}
    params = {"objective": "multiclass", "num_class": 4, "learning_rate": 0.1, "num_leaves": 63,
              "min_data_in_leaf": 200, "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1,
              "seed": cfg["seed"], "verbose": -1, "num_threads": 2}
    n_rounds = 300
    out = {"n_days": int(D["y"].size), "n_units": int(np.unique(D["gunit"]).size), "params": params,
           "n_rounds": n_rounds, "results": {}}
    unit_ll = {}
    for name, fs in feats.items():
        X = np.column_stack([D[f] for f in fs]).astype(np.float32)
        ll_day = np.empty(D["y"].size)
        for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, D["y"], D["gunit"])):
            ds = lgb.Dataset(X[tr], D["y"][tr], feature_name=fs, categorical_feature=["module"])
            bst = lgb.train(params, ds, num_boost_round=n_rounds)
            p = bst.predict(X[te])
            ll_day[te] = np.log(np.clip(p[np.arange(te.size), D["y"][te]], 1e-12, 1))
            print(name, "fold", k, flush=True)
        unit_ll[name] = np.bincount(D["gunit"], weights=ll_day, minlength=offset)
        out["results"][name] = {"heldout_ll_per_day": float(ll_day.mean())}
    # same units: agents (EB) and pooled baseline
    fits = pl.read_parquet(path("results/fits.parquet"))
    exp2 = json.loads(path("results/exp2_summary.json").read_text())
    best = exp2["best_agent_population"]
    ag = fits.filter(pl.col("model") == best).select(KEYS + ["eb_ll_test", "days_test"])
    base = multinomial_baseline_eb(traj).select(KEYS + [pl.col("ll_test").alias("base")])
    days_per_unit = np.bincount(D["gunit"], minlength=offset)
    cmp = units_all.with_columns(A=pl.Series(unit_ll["A_state_person"][units_all["gunit"].to_numpy()]),
                                 B=pl.Series(unit_ll["B_plus_lags"][units_all["gunit"].to_numpy()]),
                                 nd=pl.Series(days_per_unit[units_all["gunit"].to_numpy()]))
    cmp = cmp.filter(pl.col("nd") > 0).join(ag, on=KEYS).join(base, on=KEYS)
    assert (cmp["nd"] == cmp["days_test"]).all(), "day counts differ between ceiling and agents"
    nd = cmp["days_test"].sum()
    pop = {"agent_" + best: float(cmp["eb_ll_test"].sum() / nd), "pooled_baseline": float(cmp["base"].sum() / nd),
           "ceiling_A_state_person": float(cmp["A"].sum() / nd), "ceiling_B_plus_lags": float(cmp["B"].sum() / nd)}
    gap = pop["ceiling_A_state_person"] - pop["pooled_baseline"]
    out.update(best_agent=best, n_units_compared=cmp.height, n_days_compared=int(nd),
               heldout_ll_per_day_same_units=pop,
               share_of_ceiling_A_gain_captured_by_agent=float((pop["agent_" + best] - pop["pooled_baseline"]) / gap) if gap > 0 else None,
               ceiling_A_minus_agent_millinats=1000 * (pop["ceiling_A_state_person"] - pop["agent_" + best]),
               lag_gain_millinats=1000 * (pop["ceiling_B_plus_lags"] - pop["ceiling_A_state_person"]))
    save_json(out, "results/ceiling.json")
    print(json.dumps({k: out[k] for k in ("heldout_ll_per_day_same_units", "share_of_ceiling_A_gain_captured_by_agent",
                                          "ceiling_A_minus_agent_millinats", "lag_gain_millinats")}, indent=1))
