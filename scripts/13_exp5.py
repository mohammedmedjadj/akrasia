"""Step 13: Experiment 5 — learned discount function (JAX), per module on a random subsample of
units with ≥ 2 windows (DECISIONS.md D-028). Compares held-out log-likelihood with the four
parametric models on the same units and windows.

Outputs: results/exp5_summary.json, results/exp5_discount_curves.csv, figures/fig5_learned_discount.{pdf,png}.
"""
import json
import os
import time

import numpy as np
import polars as pl

from akrasia import neural_discount as nd
from akrasia import plots
from akrasia.agents import MODELS, reward_saturating
from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.fit import count_matrix
from akrasia.weekday import weekday_bias

N_UNITS = int(os.environ.get("EXP5_N_UNITS", "400"))
MODULES = os.environ.get("EXP5_MODULES")

if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config("models")
    T, e_max = cfg["t_max"], cfg["e_max"]
    c = float(cfg["grid"]["c"]["lo"])
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    fits = pl.read_parquet(path("results/fits.parquet"))
    keys = ["code_module", "code_presentation", "id_student"]
    summary, curves = {"n_units_per_module": N_UNITS, "modules": {}}, []
    mods = MODULES.split(",") if MODULES else sorted(traj["code_module"].unique().to_list())
    cache = path(f"data/cache/exp5_{cfg.get('version', 'v1')}")
    cache.mkdir(parents=True, exist_ok=True)
    for mod in mods:
        cfile = cache / f"{mod}.json"
        if cfile.exists():                       # resumable: one cached result per module
            cached = json.loads(cfile.read_text())
            summary["modules"][mod] = cached["summary"]
            curves += cached["curves"]
            print(mod, "cached", flush=True)
            continue
        rng = np.random.default_rng([cfg["seed"], ord(mod[0])])
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        t, units = units_for_module(sub)
        elig = units.filter(pl.col("n_windows") >= 2)
        pick = np.sort(rng.choice(elig["unit"].to_numpy(), size=min(N_UNITS, elig.height), replace=False))
        sel = units.filter(pl.col("unit").is_in(pick)).with_row_index("k")
        tt = t.join(sel.select("unit", "k"), on="unit")
        Nf = count_matrix(tt.filter(pl.col("split") == "fit")["k"].to_numpy(),
                          tt.filter(pl.col("split") == "fit")["effort"].to_list(), sel.height, T, e_max).toarray()
        Nt = count_matrix(tt.filter(pl.col("split") == "test")["k"].to_numpy(),
                          tt.filter(pl.col("split") == "test")["effort"].to_list(), sel.height, T, e_max).toarray()
        R = reward_saturating(np.arange(e_max + 1), kappa).astype(np.float32)
        bias = weekday_bias(t, T) if cfg.get("weekday_bias") else None
        q = sel.select(keys).join(fits.filter(pl.col("model") == "QHN"), on=keys, how="left")
        init = {"w": np.full(T - 1, np.log(np.expm1(0.05)), dtype=np.float32),
                "log_f": np.log(q["fit_f"].to_numpy() + 1e-3).astype(np.float32),
                "log_lam": np.log(q["fit_lam"].to_numpy()).astype(np.float32)}
        params, hist = nd.fit(Nf, R, c, T, init, maxiter=60, bias=bias)
        ll_test = nd.heldout_ll(params, Nt, R, c, T, bias=bias)
        days = Nt.sum(1)
        par = sel.select(keys).join(fits, on=keys).filter(pl.col("n_windows") >= 2)
        para = {m: float(par.filter(pl.col("model") == m)["ll_test"].sum() / days.sum()) for m in MODELS}
        para_eb = {m: float(par.filter(pl.col("model") == m)["eb_ll_test"].sum() / days.sum()) for m in MODELS}
        D = np.asarray(nd.discount_curve(params["w"], T))
        med = {m: float(par.filter(pl.col("model") == m)["eb_disc"].median()) for m in MODELS}
        med_d = float(par.filter(pl.col("model") == "QHN")["eb_delta"].median())
        s = np.arange(T)
        ref = {"learned": D, "EXP": med["EXP"] ** s, "HYP": 1 / (1 + med["HYP"] * s),
               "QHN": np.where(s == 0, 1.0, med["QHN"] * med_d ** s)}
        for k, v in ref.items():
            curves += [{"code_module": mod, "curve": k, "s": int(i), "D": float(x)} for i, x in enumerate(v)]
        summary["modules"][mod] = {"n_units": int(sel.height), "kappa": kappa,
                                   "heldout_ll_per_day_learned": float(ll_test.sum() / days.sum()),
                                   "heldout_ll_per_day_parametric_same_units": para,
                                   "heldout_ll_per_day_parametric_eb_same_units": para_eb,
                                   "median_fitted_disc_same_units": med, "optimizer": hist,
                                   "D_learned": D.tolist()}
        cfile.write_text(json.dumps({"summary": summary["modules"][mod],
                                     "curves": [c for c in curves if c["code_module"] == mod]}))
        print(mod, summary["modules"][mod]["heldout_ll_per_day_learned"], para, f"{time.time() - t0:.0f}s", flush=True)
    save_json(summary, "results/exp5_summary.json")
    cv = pl.DataFrame(curves)
    cv.write_csv(path("results/exp5_discount_curves.csv"))
    plots.fig5_learned_discount(cv, path("figures"))
    print(f"done in {time.time() - t0:.0f}s")
