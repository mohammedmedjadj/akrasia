"""Step 56: predictive validity of the free-precision joint-model parameters (prereg A17.6; protocol of step 44).

Identical to step 44 except that the β-δ joint agent is QHNcs (c and λ_s free, h = 0;
configs/models_v3bcs_qhn.yaml) and its features add log λ_s and log c. Below, the description of step 44.

Windows ending before the cutoff day (100), students registered at the cutoff, labels Fail/Withdrawn = 1,
5-fold GroupKFold by presentation (as Experiment 3). Per module, the v3b β-δ agent (effort + submission +
background) is fitted by EB on the pre-cutoff windows only (κ, weekday bias and background distribution
from the same windows); features = posterior means of β, log(1 − δ), log f, log λ, ω, h.

Models: M0 = Experiment 3's three v2 EB parameters + module dummies; M1 = M0 + v3b features; M2 = v3b
features + module dummies; black box with and without v3b features. The sign of β is read from a
standardised logistic regression of M1 on all students, with a cluster bootstrap over presentations.
Output: results/exp3_free_lam_s.json.
"""
import json

import numpy as np
import polars as pl
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from akrasia import predict
from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import connect, csv, save_json
from akrasia.fit import loglik
from akrasia.hierarchical import npmle, posterior
from akrasia.stopfit import background_levels, count_matrices, table_stop
from akrasia.weekday import weekday_bias

V3 = ["v3_beta", "v3_log_lam_s", "v3_log_c", "v3_log_1m_delta", "v3_log_f", "v3_log_lam", "v3_omega"]


def fit_v3b_pre_cutoff(t: pl.DataFrame, cfg3: dict) -> pl.DataFrame:
    T, e_max = cfg3["t_max"], cfg3["e_max"]
    out = []
    cache = path("data/cache/predict_free_lam_s")          # resumable per module (container restarts)
    cache.mkdir(parents=True, exist_ok=True)
    for m in sorted(t["code_module"].unique().to_list()):
        if (cache / f"{m}.parquet").exists():
            out.append(pl.read_parquet(cache / f"{m}.parquet"))
            print(m, "cached", flush=True)
            continue
        sub = t.filter(pl.col("code_module") == m)
        kappa = float(sub["total_effort"].median())
        tt, units = units_for_module(sub)
        bias = weekday_bias(tt.drop("split"), T)
        bg = background_levels(tt, T)
        Nj, _ = count_matrices(tt["unit"].to_numpy(), tt["effort"].to_list(), tt["submission_rel_deadline"].to_list(),
                               tt["submitted"].to_list(), tt["H"].to_list(), units.height, T, e_max)
        joint, marg, gr = table_stop("QHN", kappa, cfg3, bias=bias, background=bg)
        del marg
        ll = loglik(Nj, joint)
        del joint                                   # memory: the table is not needed after the likelihoods
        post = posterior(ll, npmle(ll)[0])
        out.append(units.select(predict.KEYS).with_columns(
            v3_beta=post @ gr["disc"], v3_log_1m_delta=post @ np.log(1 - gr["delta"] + 1e-3),
            v3_log_f=post @ np.log(gr["f"] + 1e-3), v3_log_lam=post @ np.log(gr["lam"]),
            v3_omega=post @ gr["omega"], v3_log_lam_s=post @ np.log(gr["lam_s"]), v3_log_c=post @ np.log(gr["c"])))
        out[-1].write_parquet(cache / f"{m}.parquet")
        del ll, post
        print(m, flush=True)
    return pl.concat(out)


if __name__ == "__main__":
    cfg_m, cfg = load_config("models"), load_config("predict")
    cfg3 = yaml.safe_load(path("configs/models_v3bcs_qhn.yaml").read_text())
    cutoff = cfg["cutoff_day"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    rel = pl.col("submission_rel_deadline")
    traj = traj.filter(~(pl.col("submitted") & (rel < 0) & (-rel > pl.col("H") - 1)))   # as A7 / v3
    t = predict.eligible_windows(traj, cutoff)
    info = connect().sql(f"SELECT code_module, code_presentation, CAST(id_student AS BIGINT) AS id_student, "
                         f"final_result FROM {csv('studentInfo')}").pl()
    y = predict.labels(info, cfg["positive_classes"])
    v2 = predict.fit_pre_cutoff(t, "EXP", cfg_m)
    v3 = fit_v3b_pre_cutoff(t, cfg3)
    raw = predict.raw_features(t, cutoff)
    df = v2.join(v3, on=predict.KEYS).join(raw, on=predict.KEYS).join(y, on=predict.KEYS)
    mod_d = df["code_module"].to_dummies(drop_first=True).to_numpy().astype(float)
    base = df.select(["eb_disc_tr", "eb_log_f", "eb_log_lam"]).to_numpy()
    v3x = df.select(V3).to_numpy()
    raw_cols = [c for c in raw.columns if c not in predict.KEYS]
    Xr = df.select(raw_cols).to_numpy().astype(float)
    yv = df["y"].to_numpy()
    groups = (df["code_module"] + "_" + df["code_presentation"]).to_numpy()
    sets = {"M0_v2_params": (np.column_stack([base, mod_d]), "logistic"),
            "M1_v2_plus_v3b": (np.column_stack([base, v3x, mod_d]), "logistic"),
            "M2_v3b_params": (np.column_stack([v3x, mod_d]), "logistic"),
            "raw_lightgbm": (np.column_stack([Xr, mod_d]), "lgbm"),
            "raw_plus_v3b_lightgbm": (np.column_stack([Xr, v3x, mod_d]), "lgbm")}   # "v3b" = QHNcs here
    res = {}
    for name, (X, kind) in sets.items():
        a = predict.cv_auc(X, yv, groups, kind, cfg)
        res[name] = {"auc_folds": a, "auc_mean": float(np.mean(a)), "auc_sd": float(np.std(a, ddof=1))}
        print(name, round(np.mean(a), 4), flush=True)
    gain = np.array(res["M1_v2_plus_v3b"]["auc_folds"]) - np.array(res["M0_v2_params"]["auc_folds"])
    # standardised logistic coefficients of M1 (all students) with a cluster bootstrap over presentations
    names = ["v2_disc", "v2_log_f", "v2_log_lam"] + V3
    X1 = np.column_stack([base, v3x])
    def coefs(idx):
        Xs = StandardScaler().fit_transform(X1[idx])
        clf = LogisticRegression(max_iter=5000).fit(np.column_stack([Xs, mod_d[idx]]), yv[idx])
        return clf.coef_[0][: len(names)]
    rng = np.random.default_rng(cfg["seed"])
    full = coefs(np.arange(yv.size))
    ug = np.unique(groups)
    boot = []
    for _ in range(1000):
        pick = rng.choice(ug, ug.size, replace=True)
        idx = np.concatenate([np.nonzero(groups == g)[0] for g in pick])
        boot.append(coefs(idx))
    boot = np.array(boot)
    coef = {n: {"coef": float(full[i]), "ci95": np.percentile(boot[:, i], [2.5, 97.5]).tolist()} for i, n in enumerate(names)}
    out = {"cutoff_day": cutoff, "n_units": df.height, "positive_rate": float(yv.mean()), "results": res,
           "auc_gain_M1_minus_M0": {"folds": gain.tolist(), "mean": float(gain.mean())},
           "standardised_coefficients_M1": coef,
           "prereg_A17_6": {"auc_gain_gt_0.005": bool(gain.mean() > 0.005),
                            "beta_coefficient_negative": bool(coef["v3_beta"]["ci95"][1] < 0)},
           "spearman_v3_beta_vs_v2_disc": float(pl.DataFrame({"a": df["v3_beta"], "b": df["eb_disc_tr"]}).select(
               pl.corr("a", "b", method="spearman")).item())}
    save_json(out, "results/exp3_free_lam_s.json")
    print(json.dumps({k: out[k] for k in ("auc_gain_M1_minus_M0", "prereg_A17_6")}, indent=1))
    print({n: round(v["coef"], 3) for n, v in coef.items()})
