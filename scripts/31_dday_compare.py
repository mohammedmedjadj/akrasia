"""Step 31: deadline-day term (prereg A8 point 4) — compare the 'dday' fits with v2 main.

Population EB held-out log-likelihood per day per agent with the module-level deadline-day term,
paired differences with the v2 main fits on the same students, the URG gap, HYP − EXP and QHN − EXP,
and the selected terms. Output: results/dday_summary.json.
"""
import json

import numpy as np
import polars as pl

from akrasia.config import load_config, path
from akrasia.data import save_json

KEYS = ["code_module", "code_presentation", "id_student"]


def paired(a, b, days, rng, n_boot=2000):
    d = a - b
    idx = (rng.integers(0, d.size, d.size) for _ in range(n_boot))
    boot = np.array([d[i].sum() / days[i].sum() for i in idx])
    return {"diff_ll_per_day": float(d.sum() / days.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}


if __name__ == "__main__":
    cfg = load_config("models")
    rng = np.random.default_rng(cfg["seed"])
    dd = pl.read_parquet(path("results/fits_dday.parquet")).filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    main = pl.read_parquet(path("results/fits.parquet")).filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    urg = pl.read_parquet(path("results/fits_urg.parquet")).filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    main = pl.concat([main.select(KEYS + ["model", "eb_ll_test", "days_test"]),
                      urg.select(KEYS + ["model", "eb_ll_test", "days_test"])])
    w = dd.pivot(on="model", index=KEYS + ["days_test"], values="eb_ll_test")
    m = main.pivot(on="model", index=KEYS + ["days_test"], values="eb_ll_test")
    models = [x for x in ("EXP", "HYP", "QHN", "QHS", "URG") if x in w.columns]
    j = w.join(m.drop("days_test"), on=KEYS, suffix="_main")
    days = j["days_test"].to_numpy()
    col = lambda c: j[c].to_numpy()
    pop = {x: float(col(x).sum() / days.sum()) for x in models}
    pop_main = {x: float(col(f"{x}_main").sum() / days.sum()) for x in models}
    best = max([x for x in models if x != "URG"], key=pop.get)
    gains = {x: paired(col(x), col(f"{x}_main"), days, rng) for x in models}
    tests = {"URG_minus_best": {"best": best, **paired(col("URG"), col(best), days, rng)},
             "QHN_minus_EXP": paired(col("QHN"), col("EXP"), days, rng),
             "HYP_minus_EXP": paired(col("HYP"), col("EXP"), days, rng)}
    terms = json.loads(path("results/dday_terms.json").read_text())
    d = {k: v["d"] for k, v in terms.items()}
    hold = tests["URG_minus_best"]["ci95"][1] < 0 and tests["HYP_minus_EXP"]["ci95"][1] < 0
    out = {"n_units_compared": int(j.height), "terms": d, "any_term_at_grid_edge": any(v["at_grid_edge"] for v in terms.values()),
           "n_modules_d_zero": sum(v == 0 for v in d.values()),
           "terms_text": ", ".join(f"{k} {v:+.1f}" for k, v in sorted(d.items())),
           "heldout_ll_per_day_population": pop, "heldout_ll_per_day_population_main_same_units": pop_main,
           "gain_vs_main": gains, "gain_best_agent_ll_per_day": gains[best]["diff_ll_per_day"], "best_agent": best,
           "tests": tests, "conclusions_hold": bool(hold),
           "prereg_A8_4": {"d_negative_every_module": all(v < 0 for v in d.values()),
                           "every_agent_improves": all(g["ci95"][0] > 0 for g in gains.values())}}
    save_json(out, "results/dday_summary.json")
    print(json.dumps({k: out[k] for k in ("terms", "heldout_ll_per_day_population", "gain_vs_main", "tests", "prereg_A8_4")}, indent=1))
