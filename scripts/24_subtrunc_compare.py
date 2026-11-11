"""Step 24: submission-aware robustness (prereg A7) — compare the 'subtrunc' fits with v2 main.

Reports population EB held-out log-likelihood per day per agent on the truncated data, the URG gap
and the QHN−EXP difference (paired bootstrap), and whether the observed deadline-day dip shrinks
once post-submission days are removed. Output: results/subtrunc_summary.json.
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
    f = pl.read_parquet(path("results/fits_subtrunc.parquet"))
    f = f.filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    w = f.pivot(on="model", index=KEYS + ["days_test"], values="eb_ll_test")
    days = w["days_test"].to_numpy()
    models = [m for m in ("EXP", "HYP", "QHN", "QHS", "URG") if m in w.columns]
    pop = {m: float(w[m].sum() / days.sum()) for m in models}
    best = max([m for m in models if m != "URG"], key=pop.get)
    tests = {"URG_minus_best": {"best": best, **paired(w["URG"].to_numpy(), w[best].to_numpy(), days, rng)},
             "QHN_minus_EXP": paired(w["QHN"].to_numpy(), w["EXP"].to_numpy(), days, rng),
             "HYP_minus_EXP": paired(w["HYP"].to_numpy(), w["EXP"].to_numpy(), days, rng)}
    # observed mean effort at τ = 0, 1, 2 with and without post-submission days
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    rel = traj["submission_rel_deadline"].to_numpy()
    sub = traj["submitted"].to_numpy()
    H = traj["H"].to_numpy()
    full, trunc = {t: [] for t in range(3)}, {t: [] for t in range(3)}
    for e, r, s_, h in zip(traj["effort"].to_list(), rel, sub, H):
        min_tau = -r if (s_ and r is not None and r < 0) else 0
        if s_ and r is not None and -r > h - 1:
            continue
        for t in range(3):
            if t < len(e):
                full[t].append(e[len(e) - 1 - t])
                if t >= min_tau:
                    trunc[t].append(e[len(e) - 1 - t])
    dip = {f"tau{t}": {"all_days": float(np.mean(full[t])), "pre_submission_days": float(np.mean(trunc[t]))} for t in range(3)}
    main = json.loads(path("results/exp2_summary.json").read_text())["heldout_ll_per_day_population"]
    out = {"n_units_compared": int(w.height), "heldout_ll_per_day_population": pop, "best_discounting_agent": best,
           "tests": tests, "mean_effort_near_deadline": dip,
           "main_v2_population_for_reference": {m: main[m] for m in models if m in main},
           "conclusions_hold": {
               "URG_worse": tests["URG_minus_best"]["ci95"][1] < 0,
               "HYP_worse_than_EXP": tests["HYP_minus_EXP"]["ci95"][1] < 0,
               "dip_shrinks": (dip["tau1"]["pre_submission_days"] - dip["tau0"]["pre_submission_days"])
                              < (dip["tau1"]["all_days"] - dip["tau0"]["all_days"])}}
    save_json(out, "results/subtrunc_summary.json")
    print(json.dumps(out, indent=1))
