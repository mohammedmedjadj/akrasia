"""Step 39: nested robustness for the v3b present-bias signal (prereg A12).

QHNc (β-δ agent with a free effort cost c; results/fits_v3bcq.parquet) vs EXPc (results/fits_v3bc.parquet)
on held-out joint and effort log-likelihood (paired bootstrap), and the population mean of the students'
EB posterior mean β per module (with c free). Output: results/present_bias_nested.json.
"""
import numpy as np
import polars as pl

from akrasia.config import path
from akrasia.data import save_json

KEYS = ["code_module", "code_presentation", "id_student"]


def paired(a, b, days, rng, n_boot=2000):
    d = a - b
    idx = (rng.integers(0, d.size, d.size) for _ in range(n_boot))
    boot = np.array([d[i].sum() / days[i].sum() for i in idx])
    return {"diff_ll_per_day": float(d.sum() / days.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}


if __name__ == "__main__":
    rng = np.random.default_rng([20261109, 39])
    q = pl.read_parquet(path("results/fits_v3bcq.parquet")).filter(pl.col("model") == "QHN")
    e = pl.read_parquet(path("results/fits_v3bc.parquet")).filter(pl.col("model") == "EXP")
    beta = q.group_by("code_module").agg(pl.col("eb_disc").mean().alias("mean_beta"),
                                          (pl.col("eb_disc") < 0.9).mean().alias("share_beta_lt_0.9")).sort("code_module")
    j = (q.select(KEYS + ["n_windows", "days_test", pl.col("eb_ll_test_joint").alias("qj"), pl.col("eb_ll_test_effort").alias("qe")])
         .join(e.select(KEYS + [pl.col("eb_ll_test_joint").alias("cj"), pl.col("eb_ll_test_effort").alias("ce")]), on=KEYS)
         .filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0)))
    days = j["days_test"].to_numpy()
    out = {"n_units": j.height, "beta_by_module": beta.to_dicts(),
           "QHNc_minus_EXPc_joint": paired(j["qj"].to_numpy(), j["cj"].to_numpy(), days, rng),
           "QHNc_minus_EXPc_effort": paired(j["qe"].to_numpy(), j["ce"].to_numpy(), days, rng)}
    out["prereg_A12"] = {"mean_beta_lt_0.9_in_5_of_7": int((beta["mean_beta"] < 0.9).sum()) >= 5,
                         "QHNc_beats_EXPc_joint": out["QHNc_minus_EXPc_joint"]["ci95"][0] > 0}
    save_json(out, "results/present_bias_nested.json")
    print(out)
