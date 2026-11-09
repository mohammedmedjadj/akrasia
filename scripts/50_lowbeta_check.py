"""Step 50: post hoc grid-edge check for β in the joint model (prereg A16).

QHN refitted with the β axis extended downwards (results/fits_v3b_lowbeta.parquet): population mass at
β ≤ 0.1, mean β, change in held-out joint log-likelihood vs the original grid, and the sign of QHN − EXPc.
Output: results/lowbeta_check.json.
"""
import numpy as np
import polars as pl
import yaml

from akrasia.config import path
from akrasia.data import save_json
from akrasia.stopfit import grid_stop

KEYS = ["code_module", "code_presentation", "id_student"]


def paired(a, b, days, rng, n_boot=2000):
    d = a - b
    idx = (rng.integers(0, d.size, d.size) for _ in range(n_boot))
    boot = np.array([d[i].sum() / days[i].sum() for i in idx])
    return {"diff_ll_per_day": float(d.sum() / days.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}


if __name__ == "__main__":
    rng = np.random.default_rng([20261109, 50])
    cfg = yaml.safe_load(path("configs/models_v3b_lowbeta.yaml").read_text())
    gr = grid_stop("QHN", cfg)
    pri = np.load(path("results/priors_v3b_lowbeta.npz"))
    mass, mean_b = {}, {}
    for k in sorted(f for f in pri.files if f.endswith("_QHN")):
        pi = pri[k].astype(np.float64)
        pi /= pi.sum()
        mass[k[:3]] = float(pi[gr["disc"] <= 0.1 + 1e-9].sum())
        mean_b[k[:3]] = float(pi @ gr["disc"])
    sel = lambda tag, m: pl.read_parquet(path(f"results/fits_{tag}.parquet")).filter(
        (pl.col("model") == m) & (pl.col("n_windows") >= 2) & (pl.col("days_test") > 0)).select(
        KEYS + ["days_test", pl.col("eb_ll_test_joint").alias(tag)])
    j = sel("v3b_lowbeta", "QHN").join(sel("v3b", "QHN").drop("days_test"), on=KEYS).join(
        sel("v3bc", "EXP").drop("days_test"), on=KEYS)
    days = j["days_test"].to_numpy()
    out = {"mass_beta_le_0.1_by_module": mass, "mean_beta_by_module": mean_b,
           "mass_beta_le_0.1": float(np.mean(list(mass.values()))), "mean_beta": float(np.mean(list(mean_b.values()))),
           "joint_gain_vs_v3b": paired(j["v3b_lowbeta"].to_numpy(), j["v3b"].to_numpy(), days, rng),
           "qhn_lowbeta_minus_expc": paired(j["v3b_lowbeta"].to_numpy(), j["v3bc"].to_numpy(), days, rng)}
    out["qhn_minus_expc_positive"] = out["qhn_lowbeta_minus_expc"]["ci95"][0] > 0
    save_json(out, "results/lowbeta_check.json")
    print(out)
