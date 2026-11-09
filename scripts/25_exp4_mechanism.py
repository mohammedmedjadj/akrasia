"""Step 25: why do simulated interim deadlines help some agents and hurt others? (prereg A8 point 1)

SIMULATION ONLY (CLAUDE.md §1.3). Exploratory decomposition of the Experiment 4 effect.
QHN agents (δ = 1, no weekday bias, κ of module DDD, H = 35) on a β × λ grid, for two start costs
(f = 0 and the median f of the fitted populations). For each cell: mean final reward and completion
(≥ 80 % of the maximum reward) under one (S0) or three (S2) evenly spaced deadlines.

Decomposition of Δ = S2 − S0 at each (λ, f):
  split penalty      = Δ(β = 1)                 (agents without present bias)
  commitment effect  = Δ(β) − Δ(β = 1)

The fitted population (results/exp4_agents.parquet) is then located on this map: share of agents
whose mean reward rises with interim deadlines, by tercile of λ. Finally, the "choice regime" of the
fitted EB populations (app/priors.npz, real-data fits): the share of population mass for which
working is never worth it for a noiseless agent, i.e. max_e [R(e) − c e² − f] ≤ 0 even on the
deadline day with nothing done (then any study activity of that agent comes from the graded softmax
response to value differences, not from a plan to work).
Output: results/exp4_mechanism.json, figures/fig7_exp4_mechanism.{pdf,png}.
"""
import numpy as np
import polars as pl

from akrasia import plots
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.policy_tables import grid
from akrasia.simulate import even_segments, run_schedule

BETAS = np.round(np.linspace(0.1, 1.0, 10), 2)
LAMS = np.geomspace(3.0, 3000.0, 13)
N_RUNS = 400

if __name__ == "__main__":
    cfg, cfg_m = load_config("simulate"), load_config("models")
    c = float(cfg_m["grid"]["c"]["lo"])
    H = cfg["horizon"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    kappa = float(traj.filter(pl.col("code_module") == "DDD")["total_effort"].median())
    agents = pl.read_parquet(path("results/exp4_agents.parquet"))
    f_pop = float(agents.filter(pl.col("model") == "QHN")["f"].median())
    out = {"module_kappa": "DDD", "kappa": kappa, "H": H, "betas": BETAS.tolist(), "lams": LAMS.tolist(),
           "n_runs": N_RUNS, "f_values": {"zero": 0.0, "population_median": f_pop}, "maps": {}}
    for fname, f in out["f_values"].items():
        rng = np.random.default_rng([cfg["seed"], 25, int(f * 1e6)])
        B, L = np.meshgrid(BETAS, LAMS, indexing="ij")
        th = {"disc": B.ravel(), "lam": L.ravel(), "f": np.full(B.size, f), "delta": np.ones(B.size)}
        res = {}
        for s, nd in (("S0", 1), ("S2", 3)):
            r = run_schedule("QHN", th, kappa, H, even_segments(H, nd), N_RUNS, rng, c,
                             cfg["last_days"], cfg["completion_threshold"])
            res[s] = {k: r[k].reshape(B.shape) for k in ("mean_reward", "completion")}
        d_rew = res["S2"]["mean_reward"] - res["S0"]["mean_reward"]
        d_cmp = res["S2"]["completion"] - res["S0"]["completion"]
        penalty = d_rew[-1]                                 # β = 1 row
        out["maps"][fname] = {
            "S0_mean_reward": res["S0"]["mean_reward"].tolist(),
            "delta_mean_reward": d_rew.tolist(), "delta_completion": d_cmp.tolist(),
            "split_penalty_by_lam": penalty.tolist(),
            "commitment_effect": (d_rew - penalty[None, :]).tolist(),
            "share_cells_reward_up_beta_lt_1": float((d_rew[:-1] > 0).mean()),
            "split_penalty_range": [float(penalty.min()), float(penalty.max())],
            "max_commitment_effect": float((d_rew - penalty[None, :]).max()),
        }
    # where is the fitted population?
    q = agents.with_columns(gain=pl.col("S2_mean_reward") - pl.col("S0_mean_reward"))
    pop = {}
    for m in ("EXP", "QHN", "QHS"):
        g = q.filter(pl.col("model") == m)
        cuts = np.quantile(g["lam"].to_numpy(), [1 / 3, 2 / 3])
        g = g.with_columns(lam_tercile=pl.when(pl.col("lam") <= cuts[0]).then(0)
                           .when(pl.col("lam") <= cuts[1]).then(1).otherwise(2))
        by = g.group_by("lam_tercile").agg((pl.col("gain") > 0).mean().alias("share_up"),
                                            pl.col("gain").mean().alias("mean_gain"),
                                            pl.col("lam").median().alias("median_lam")).sort("lam_tercile")
        pop[m] = {"share_reward_up": float((g["gain"] > 0).mean()), "median_lam": float(g["lam"].median()),
                  "median_f": float(g["f"].median()),
                  "lam_tercile_cuts": cuts.tolist(), "by_lam_tercile": by.to_dicts()}
        if m == "QHN":
            pb = g.filter(pl.col("disc") < 0.999)
            pop[m]["share_reward_up_beta_lt_1"] = float((pb["gain"] > 0).mean()) if pb.height else float("nan")
    out["fitted_population"] = pop
    priors = np.load(path("app/priors.npz"))
    regime, precise = {}, {}
    for m in ("EXP", "HYP", "QHN", "QHS"):
        gr = grid(m, cfg_m)
        for mod in sorted(traj["code_module"].unique().to_list()):
            kap = float(traj.filter(pl.col("code_module") == mod)["total_effort"].median())
            e = np.arange(1, 4)
            gain = (1 - np.exp(-e / kap))[None, :] - c * e[None, :] ** 2 - gr["f"][:, None]
            pi = priors[f"{mod}_{m}"].astype(np.float64)
            pi /= pi.sum()
            regime.setdefault(m, {})[mod] = float(pi[gain.max(1) <= 0].sum())
            precise.setdefault(m, {})[mod] = float(pi[(gr["lam"] >= 100) & (gr["f"] <= 0.03)].sum())
    out["share_never_worth_working"] = regime
    # mass where the Cramér–Rao analysis finds β identifiable with a few windows (λ ≥ 100, f ≤ 0.03)
    out["share_precise_low_cost"] = precise
    save_json(out, "results/exp4_mechanism.json")
    plots.fig7_exp4_mechanism(out, path("figures"))
    for fname, mp in out["maps"].items():
        print(fname, "penalty range", mp["split_penalty_range"], "max commitment", mp["max_commitment_effect"],
              "share β<1 cells up", mp["share_cells_reward_up_beta_lt_1"])
    print({m: (v["share_reward_up"], v["median_lam"]) for m, v in pop.items()})
