"""Step 10: Experiment 3 — 3 interpretable parameters vs a black box (CLAUDE.md §7).

Uses the model with the best population held-out log-likelihood in Experiment 2
(results/exp2_summary.json). Outputs results/exp3_summary.json.
"""
import json

import numpy as np
import polars as pl

from akrasia import predict
from akrasia.config import load_config, path
from akrasia.data import csv, connect, save_json

if __name__ == "__main__":
    cfg_m, cfg = load_config("models"), load_config("predict")
    cutoff = cfg["cutoff_day"]
    exp2 = json.loads(path("results/exp2_summary.json").read_text())
    pop = {m: v for m, v in exp2["heldout_ll_per_day_population"].items() if m in ("EXP", "HYP", "QHN", "QHS")}
    model = max(pop, key=pop.get)
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    t = predict.eligible_windows(traj, cutoff)
    info = connect().sql(f"SELECT code_module, code_presentation, CAST(id_student AS BIGINT) AS id_student, "
                         f"final_result FROM {csv('studentInfo')}").pl()
    y = predict.labels(info, cfg["positive_classes"])
    params = predict.fit_pre_cutoff(t, model, cfg_m)
    raw = predict.raw_features(t, cutoff)
    df = params.join(raw, on=predict.KEYS).join(y, on=predict.KEYS)
    tr_disc = {"EXP": lambda v: np.log(np.maximum(1 - v, 1e-6)), "HYP": np.log, "QHN": lambda v: v, "QHS": lambda v: v}[model]
    mod_d = df["code_module"].to_dummies(drop_first=True).to_numpy().astype(float)
    # v2 primary: empirical-Bayes posterior means (3 numbers; 4 for β-δ agents, which have δ)
    eb_cols = ["eb_disc_tr", "eb_log_f", "eb_log_lam"] + (["eb_delta"] if model in ("QHN", "QHS") else [])
    P = np.column_stack([df.select(eb_cols).to_numpy(), mod_d])
    P_mle = np.column_stack([tr_disc(df["p_disc"].to_numpy()), np.log(df["p_f"].to_numpy() + 1e-4),
                             np.log(df["p_lam"].to_numpy()), mod_d])
    raw_cols = [c for c in raw.columns if c not in predict.KEYS]
    Xr = np.column_stack([df.select(raw_cols).to_numpy().astype(float), mod_d])
    Xb = np.column_stack([P, df.select(raw_cols).to_numpy().astype(float)])
    yv = df["y"].to_numpy()
    groups = (df["code_module"] + "_" + df["code_presentation"]).to_numpy()
    res = {}
    for name, X, kind in [("params_logistic", P, "logistic"), ("raw_lightgbm", Xr, "lgbm"), ("both_lightgbm", Xb, "lgbm"),
                          ("params_lightgbm", P, "lgbm"), ("raw_logistic", Xr, "logistic"),
                          ("params_mle_logistic", P_mle, "logistic")]:
        a = predict.cv_auc(X, yv, groups, kind, cfg)
        res[name] = {"auc_folds": a, "auc_mean": float(np.mean(a)), "auc_sd": float(np.std(a, ddof=1))}
        print(name, round(np.mean(a), 3), round(np.std(a, ddof=1), 3), flush=True)
    out = {"model_for_parameters": model, "parameter_features": eb_cols, "model_version": cfg_m.get("version", "v1"), "cutoff_day": cutoff, "n_units": df.height,
           "positive_rate": float(yv.mean()), "n_groups": int(len(set(groups))), "cv": "GroupKFold(5) by presentation",
           "raw_features": raw_cols, "results": res,
           "headline_ratio_auc_params_over_blackbox": res["params_logistic"]["auc_mean"] / res["raw_lightgbm"]["auc_mean"],
           "headline_ratio_above_chance": (res["params_logistic"]["auc_mean"] - 0.5) / (res["raw_lightgbm"]["auc_mean"] - 0.5)}
    save_json(out, "results/exp3_summary.json")
    print(json.dumps({k: v for k, v in out.items() if k not in ("results", "raw_features")}, indent=1))
