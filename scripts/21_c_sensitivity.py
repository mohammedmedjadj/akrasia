"""Step 21: sensitivity to the fixed quadratic cost c (DECISIONS D-023): refit EXP and QHN with
c ∈ {0.001, 0.003 (main), 0.01} on two modules (EB, weekday bias) and compare population held-out
log-likelihood and population parameter summaries. Output: results/c_sensitivity.json."""
import copy
import json

import numpy as np
import polars as pl

from akrasia.compare import fit_module, units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.weekday import weekday_bias

MODULES = ["DDD", "GGG"]
C_VALUES = [0.001, 0.003, 0.01]

if __name__ == "__main__":
    cfg0 = load_config("models")
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    out = {"modules": MODULES, "c_values": C_VALUES, "results": []}
    for mod in MODULES:
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        bias = weekday_bias(units_for_module(sub)[0], cfg0["t_max"])
        for c in C_VALUES:
            cfg = copy.deepcopy(cfg0)
            cfg["grid"]["c"] = {"kind": "lin", "lo": c, "hi": c, "n": 1}
            f = fit_module(sub, kappa, cfg, models=["EXP", "QHN"], bias=bias)
            f = f.filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
            for m in ("EXP", "QHN"):
                g = f.filter(pl.col("model") == m)
                out["results"].append({
                    "module": mod, "c": c, "model": m,
                    "eb_heldout_ll_per_day": float(g["eb_ll_test"].sum() / g["days_test"].sum()),
                    "median_eb_disc": float(g["eb_disc"].median()), "median_eb_delta": float(g["eb_delta"].median()),
                    "median_eb_f": float(g["eb_f"].median()), "share_eb_beta_lt_0.9": float((g["eb_disc"] < 0.9).mean()) if m == "QHN" else None})
                print(out["results"][-1], flush=True)
    save_json(out, "results/c_sensitivity.json")
