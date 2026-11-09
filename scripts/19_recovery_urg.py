"""Step 19: recovery of the fifth competitor URG (prereg A6): parameter recovery (MLE and EB) and a
population-level comparison against EXP on URG- and EXP-generated populations (module DDD).
Output: results/recovery_urg.json."""
import json

import numpy as np
import polars as pl

from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.fit import loglik
from akrasia.hierarchical import npmle, posterior_predictive_ll
from akrasia.policy_tables import table
from akrasia.recovery import (
    counts_for,
    parameter_recovery,
    sample_interior,
    simulate_agents,
)
from akrasia.weekday import weekday_bias

if __name__ == "__main__":
    cfg = load_config("models")
    rc = cfg["recovery"]
    rng = np.random.default_rng(cfg["seed"] + 11)
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == rc["module"])
    H_pool, kappa = traj["H"].to_numpy(), float(traj["total_effort"].median())
    bias = weekday_bias(units_for_module(traj)[0], cfg["t_max"])
    tabs = {m: table(m, kappa, cfg, bias=bias) for m in ("URG", "EXP")}
    res = parameter_recovery("URG", *tabs["URG"], kappa, H_pool, cfg, rc["n_agents"], rc["n_windows"], rng, bias=bias)
    res.pop("true"), res.pop("recovered"), res.pop("eb_post_mean_disc_sampling_scale")
    pop = {}
    for gen in ("URG", "EXP"):
        th = sample_interior(gen, cfg, 1000, rng)
        seqs = simulate_agents(gen, th, kappa, H_pool, rc["n_windows"], cfg, rng, bias=bias)
        Nf, Nt = counts_for(seqs, [0, 2, 4], cfg), counts_for(seqs, [1, 3, 5], cfg)
        pu = {}
        for m in ("URG", "EXP"):
            llf, llt = loglik(Nf, tabs[m][0]), loglik(Nt, tabs[m][0])
            pu[m] = posterior_predictive_ll(llf, llt, npmle(llf)[0])
        d = pu["URG"] - pu["EXP"]
        boot = np.array([d[rng.integers(0, d.size, d.size)].sum() for _ in range(1000)])
        pop[gen] = {"URG_minus_EXP_per_day": float(d.sum() / Nt.sum()),
                    "bootstrap_share_URG_wins": float(np.mean(boot > 0))}
    out = {"model_version": cfg.get("version"), "parameter_recovery": res, "population_comparison": pop}
    save_json(out, "results/recovery_urg.json")
    print(json.dumps(out, indent=1)[:2500])
