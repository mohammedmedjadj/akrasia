"""Step 18: post-fit population-level recovery (prereg A5, point 2) — model v2.

For selected modules, simulate a population of students whose parameters are drawn from the FITTED
empirical-Bayes population distribution (app/priors.npz), with the module's κ, weekday bias and
real window lengths (6 windows each). Then:

1. Refit the same model by EB and compare population summaries (share β < 1, median β, median δ,
   median f) between the generating and the recovered population distributions.
2. Power check for H5: simulate a QHN population (from the fitted QHN distribution) and an EXP
   population (from the fitted EXP distribution); fit both EXP and QHN by EB on fit windows and
   compare population held-out log-likelihood. If the QHN-generated population is reliably
   attributed to QHN, the real-data H5 result is informative rather than a lack of power.

Outputs: results/population_recovery.json.
"""
import json
import time

import numpy as np
import polars as pl

from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.fit import grid_mle  # noqa: F401
from akrasia.hierarchical import npmle, posterior_predictive_ll
from akrasia.policy_tables import grid, table
from akrasia.recovery import counts_for, simulate_agents
from akrasia.fit import loglik
from akrasia.weekday import weekday_bias

MODULES = ["DDD", "BBB"]
N_AGENTS = 2000
N_WINDOWS = 6


def summaries(pi, gr):
    pi = pi / pi.sum()

    def wq(x, q):
        o = np.argsort(x)
        return float(x[o][np.searchsorted(np.cumsum(pi[o]), q)])
    return {"share_beta_lt_1": float(pi[gr["disc"] < 0.999].sum()) if "disc" in gr else None,
            "median_disc": wq(gr["disc"], 0.5), "median_delta": wq(gr["delta"], 0.5),
            "median_f": wq(gr["f"], 0.5), "median_lam": wq(gr["lam"], 0.5)}


if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config("models")
    rng = np.random.default_rng(cfg["seed"] + 7)
    priors = np.load(path("app/priors.npz"))
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    out = {"model_version": cfg.get("version"), "n_agents": N_AGENTS, "n_windows": N_WINDOWS, "modules": {}}
    for mod in MODULES:
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        bias = weekday_bias(units_for_module(sub)[0], cfg["t_max"])
        H_pool = sub["H"].to_numpy()
        tabs, grs = {}, {}
        for m in ("EXP", "QHN"):
            tabs[m], grs[m] = table(m, kappa, cfg, bias=bias)
        res = {}
        seqs_by_gen = {}
        for gen in ("EXP", "QHN"):
            gr = grs[gen]
            pi_true = priors[f"{mod}_{gen}"].astype(np.float64)
            idx = rng.choice(pi_true.size, size=N_AGENTS, p=pi_true / pi_true.sum())
            theta = {k: gr[k][idx] for k in ("disc", "c", "f", "delta", "lam")}
            seqs = simulate_agents(gen, theta, kappa, H_pool, N_WINDOWS, cfg, rng, bias=bias)
            seqs_by_gen[gen] = seqs
            # 1. parameter-distribution recovery (same model)
            N_all = counts_for(seqs, range(N_WINDOWS), cfg)
            pi_hat, _ = npmle(loglik(N_all, tabs[gen]))
            true_emp = np.bincount(idx, minlength=pi_true.size).astype(float)
            res[f"{gen}_population_recovery"] = {"generating_sample": summaries(true_emp, gr),
                                                 "generating_prior": summaries(pi_true, gr),
                                                 "recovered": summaries(pi_hat, gr)}
            # 2. population-level model comparison on held-out windows
            fit_w, test_w = list(range(0, N_WINDOWS, 2)), list(range(1, N_WINDOWS, 2))
            Nf, Nt = counts_for(seqs, fit_w, cfg), counts_for(seqs, test_w, cfg)
            days = Nt.sum()
            tot = {}
            per_unit = {}
            for m in ("EXP", "QHN"):
                llf, llt = loglik(Nf, tabs[m]), loglik(Nt, tabs[m])
                pi_f, _ = npmle(llf)
                per_unit[m] = posterior_predictive_ll(llf, llt, pi_f)
                tot[m] = float(per_unit[m].sum() / days)
            d = per_unit["QHN"] - per_unit["EXP"]
            boot = np.array([d[rng.integers(0, d.size, d.size)].sum() / days for _ in range(2000)])
            res[f"{gen}_generated_model_comparison"] = {
                "heldout_ll_per_day": tot, "QHN_minus_EXP": float(d.sum() / days),
                "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                "winner": max(tot, key=tot.get)}
            print(mod, gen, json.dumps(res[f"{gen}_population_recovery"]["recovered"]),
                  res[f"{gen}_generated_model_comparison"]["winner"], f"{time.time() - t0:.0f}s", flush=True)
        out["modules"][mod] = res
    save_json(out, "results/population_recovery.json")
    print(json.dumps(out, indent=1)[:4000])
