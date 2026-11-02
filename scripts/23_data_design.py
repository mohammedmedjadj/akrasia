"""Step 23: data-design study — how much data per student would identify present bias?

Simulation only (DECISIONS D-051). Students are drawn from the FITTED empirical-Bayes population
distributions of module DDD (QHN population, and EXP population as a null), with DDD's κ, weekday
bias and window lengths, and given n_windows ∈ {3, 6, 12, 24, 48} assessment windows each
(OULAD students have a median of 6). For each design:

* individual recovery (QHN refitted by EB on all windows): Pearson r between true and posterior-mean
  β, log(1 − δ), log(f + 0.001), log λ;
* population-level model comparison (EB, odd windows fit / even windows test): share of bootstrap
  resamples in which QHN beats EXP when the truth is QHN (power) and when the truth is EXP (false
  positive rate).

Output: results/data_design.json, figures/fig6_data_design.{pdf,png}.
"""
import json
import os
import time

import numpy as np
import polars as pl

from akrasia import plots
from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.fit import loglik
from akrasia.hierarchical import npmle, posterior, posterior_predictive_ll
from akrasia.policy_tables import table
from akrasia.recovery import counts_for, simulate_agents
from akrasia.weekday import weekday_bias

MODULE = "DDD"
N_STUDENTS = int(os.environ.get("DD_N", 800))
DESIGNS = [int(x) for x in os.environ.get("DD_WINDOWS", "3,6,12,24,48").split(",")]
REPS = [int(x) for x in os.environ.get("DD_REPS", "0,1,2").split(",")]   # independent simulated populations


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config("models")
    base_seed = cfg["seed"] + 23
    priors = np.load(path("app/priors.npz"))
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == MODULE)
    kappa = float(traj["total_effort"].median())
    bias = weekday_bias(units_for_module(traj)[0], cfg["t_max"])
    H_pool = traj["H"].to_numpy()
    tabs = {m: table(m, kappa, cfg, bias=bias) for m in ("EXP", "QHN")}
    outp = path("results/data_design.json")
    out = json.loads(outp.read_text()) if outp.exists() else {}
    out.setdefault("module", MODULE)
    out.setdefault("n_students", N_STUDENTS)
    runs = out.setdefault("runs", {})
    if "designs" in out and "0" not in runs:            # first run (rep 0) stored before replicates existed
        runs["0"] = out["designs"]
    for rep in REPS:
        rr = runs.setdefault(str(rep), {})
        rng = np.random.default_rng([base_seed, rep]) if rep > 0 else np.random.default_rng(base_seed)
        for nw in DESIGNS:
            if str(nw) in rr:
                continue
            res = {}
            for gen in ("QHN", "EXP"):
                tab, gr = tabs[gen]
                pi = priors[f"{MODULE}_{gen}"].astype(np.float64)
                idx = rng.choice(pi.size, size=N_STUDENTS, p=pi / pi.sum())
                theta = {k: gr[k][idx] for k in ("disc", "c", "f", "delta", "lam")}
                seqs = simulate_agents(gen, theta, kappa, H_pool, nw, cfg, rng, bias=bias)
                if gen == "QHN":
                    ll = loglik(counts_for(seqs, range(nw), cfg), tab)
                    post = posterior(ll, npmle(ll)[0])
                    res["individual_recovery_QHN"] = {
                        "beta": corr(theta["disc"], post @ gr["disc"]),
                        "log_1m_delta": corr(np.log(1 - theta["delta"] + 1e-3), post @ np.log(1 - gr["delta"] + 1e-3)),
                        "log_f": corr(np.log(theta["f"] + 1e-3), post @ np.log(gr["f"] + 1e-3)),
                        "log_lam": corr(np.log(theta["lam"]), post @ np.log(gr["lam"])),
                        "true_share_beta_lt_1": float(np.mean(theta["disc"] < 0.999)),
                        "eb_mean_prob_beta_lt_1": float(np.mean(post @ (gr["disc"] < 0.999))),
                    }
                    del ll, post
                fit_w, test_w = list(range(0, nw, 2)), list(range(1, nw, 2))
                Nf, Nt = counts_for(seqs, fit_w, cfg), counts_for(seqs, test_w, cfg)
                pu = {}
                for m in ("EXP", "QHN"):
                    llf, llt = loglik(Nf, tabs[m][0]), loglik(Nt, tabs[m][0])
                    pu[m] = posterior_predictive_ll(llf, llt, npmle(llf)[0])
                d = pu["QHN"] - pu["EXP"]
                boot = np.array([d[rng.integers(0, d.size, d.size)].sum() for _ in range(1000)])
                res[f"{gen}_generated"] = {"QHN_minus_EXP_per_day": float(d.sum() / Nt.sum()),
                                           "bootstrap_share_QHN_wins": float(np.mean(boot > 0))}
            rr[str(nw)] = res
            save_json(out, "results/data_design.json")
            print(rep, nw, json.dumps(res), f"{time.time() - t0:.0f}s", flush=True)
    # aggregate: mean over replicates (min/max kept for the figure)
    designs, spread = {}, {}
    for nw in sorted({k for r in runs.values() for k in r}, key=int):
        vals = [r[nw] for r in runs.values() if nw in r]
        agg, rng_ = {}, {}
        for block in vals[0]:
            agg[block] = {k: float(np.mean([v[block][k] for v in vals])) for k in vals[0][block]}
            rng_[block] = {k: [float(np.min([v[block][k] for v in vals])), float(np.max([v[block][k] for v in vals]))]
                           for k in vals[0][block]}
        designs[nw], spread[nw] = agg, rng_
        designs[nw]["n_replicates"] = len(vals)
    out["designs"], out["designs_min_max"] = designs, spread
    save_json(out, "results/data_design.json")
    plots.fig6_data_design(out, path("figures"))
