"""Step 35: control for the v3 comparison — is v3's worse effort prediction due to its coarser grid?

Fits the v2 EXP agent (no submission choice) on the same days as v3 and v2-subtrunc (A7 truncation),
with v3's coarser EXP grid for δ, f and λ, and scores held-out effort by the EB posterior predictive.
Output: results/v3_grid_control.json.
"""
import copy

import polars as pl
import yaml

from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.fit import count_matrix, loglik, n_days
from akrasia.hierarchical import npmle, posterior_predictive_ll
from akrasia.policy_tables import table
from akrasia.weekday import weekday_bias

KEYS = ["code_module", "code_presentation", "id_student"]

if __name__ == "__main__":
    cfg = load_config("models")
    cfg3 = yaml.safe_load(path("configs/models_v3.yaml").read_text())
    cc = copy.deepcopy(cfg)
    cc["grid"]["delta"] = cfg3["grid"]["EXP"]["disc"]
    cc["grid"]["f"] = cfg3["grid"]["EXP"]["f"]
    cc["grid"]["lam"] = cfg3["grid"]["EXP"]["lam"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    rel = pl.col("submission_rel_deadline")
    early = pl.col("submitted") & (rel < 0)
    traj = traj.filter(~(early & (-rel > pl.col("H") - 1))).with_columns(
        min_tau=pl.when(early).then(-rel).otherwise(0).cast(pl.Int64))
    rows = []
    for mod in sorted(traj["code_module"].unique().to_list()):
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        t, units = units_for_module(sub)
        bias = weekday_bias(units_for_module(sub.drop("min_tau"))[0], cfg["t_max"])
        N = {}
        for s in ("fit", "test"):
            g = t.filter(pl.col("split") == s)
            N[s] = count_matrix(g["unit"].to_numpy(), g["effort"].to_list(), units.height, cfg["t_max"], cfg["e_max"],
                                min_tau=g["min_tau"].to_list())
        tab, _ = table("EXP", kappa, cc, bias=bias)
        llf, llt = loglik(N["fit"], tab), loglik(N["test"], tab)
        del tab
        pp = posterior_predictive_ll(llf, llt, npmle(llf)[0])
        rows.append(units.with_columns(days_test=n_days(N["test"]), eb_ll_test_coarse=pp))
        print(mod, flush=True)
    d = pl.concat(rows).filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    v2 = pl.read_parquet(path("results/fits_subtrunc.parquet")).filter(pl.col("model") == "EXP").select(KEYS + ["eb_ll_test"])
    v3 = pl.read_parquet(path("results/fits_v3.parquet")).filter(pl.col("model") == "EXP").select(KEYS + ["eb_ll_test_effort"])
    j = d.select(KEYS + ["days_test", "eb_ll_test_coarse"]).join(v2, on=KEYS).join(v3, on=KEYS)
    days = j["days_test"].sum()
    out = {"n_units": j.height,
           "v2_EXP_full_grid": float(j["eb_ll_test"].sum() / days),
           "v2_EXP_v3_grid": float(j["eb_ll_test_coarse"].sum() / days),
           "v3_EXP_effort": float(j["eb_ll_test_effort"].sum() / days)}
    out["grid_effect_millinats"] = 1000 * (out["v2_EXP_v3_grid"] - out["v2_EXP_full_grid"])
    out["submission_choice_effect_millinats"] = 1000 * (out["v3_EXP_effort"] - out["v2_EXP_v3_grid"])
    save_json(out, "results/v3_grid_control.json")
    print(out)
