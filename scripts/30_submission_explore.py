"""Step 30: can agents that choose when to submit reproduce observed submission timing? (exploratory)

Design study for model v3 (docs/model_v3_submission.md); SIMULATION from the v2 fitted populations,
no new fit. Students of module DDD are drawn from the fitted EXP population (δ, f, λ; app/priors.npz)
with DDD's κ, weekday bias and window lengths; they are given a submission decision
(akrasia.stopping) with holding cost h and submission precision λ_s, and plan either as the v2 agents
("max": future selves choose optimally) or knowing their own choice noise ("soft").
Compared with the observed timing of on-time submissions in DDD (late submissions cannot occur in the
model). Output: results/submission_explore.json.
"""
import itertools

import numpy as np
import polars as pl

from akrasia.agents import reward_saturating
from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.policy_tables import grid
from akrasia.stopping import log_policy_stop, simulate_stop
from akrasia.weekday import weekday_bias

MODULE, N = "DDD", 3000
BINS = {"more_than_7_days_early": (8, 99), "4_7_days_early": (4, 7), "1_3_days_early": (1, 3), "on_deadline_day": (0, 0)}


def shares(days_early):
    d = np.asarray(days_early)
    return {k: float(((d >= lo) & (d <= hi)).mean()) for k, (lo, hi) in BINS.items()}


if __name__ == "__main__":
    cfg = load_config("models")
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == MODULE)
    kappa = float(traj["total_effort"].median())
    bias = weekday_bias(units_for_module(traj)[0], cfg["t_max"])
    ontime = traj.filter(pl.col("submitted") & (pl.col("submission_rel_deadline") <= 0)
                         & (-pl.col("submission_rel_deadline") <= pl.col("H") - 1))
    obs = shares(-ontime["submission_rel_deadline"].to_numpy())
    late = float((traj["submitted"] & (traj["submission_rel_deadline"] > 0)).mean())
    rng = np.random.default_rng([cfg["seed"], 30])
    gr = grid("EXP", cfg)
    pi = np.load(path("app/priors.npz"))[f"{MODULE}_EXP"].astype(np.float64)
    idx = rng.choice(pi.size, size=N, p=pi / pi.sum())
    th = {k: gr[k][idx] for k in ("disc", "c", "f", "lam")}
    H = rng.choice(traj["H"].to_numpy(), size=N)
    R = reward_saturating(np.arange(cfg["e_max"] + 1), kappa)
    out = {"module": MODULE, "n_agents": N, "observed_on_time": obs, "observed_share_late_of_pairs": late,
           "observed_n_on_time": ontime.height, "runs": []}
    for plan, h, ls in itertools.product(("max", "soft"), (0.0, 0.001, 0.005, 0.02), ("lam", 100.0, 1000.0)):
        lam_s = th["lam"] if ls == "lam" else np.full(N, ls)
        lp = log_policy_stop("EXP", th["disc"], th["c"], th["lam"], R, cfg["t_max"], f=th["f"], h=h, lam_s=lam_s,
                             bias=bias, plan=plan)
        acts, sub = simulate_stop(lp, H, rng)
        days_early = H - 1 - sub
        sim = shares(days_early)
        tv = 0.5 * sum(abs(sim[k] - obs[k]) for k in BINS)
        out["runs"].append({"plan": plan, "h": h, "lam_s": ls, "simulated": sim, "total_variation_vs_observed": tv,
                            "mean_effort_before_submission": float(np.where(acts >= 0, acts, 0).sum(1).mean())})
        print(plan, h, ls, {k: round(v, 2) for k, v in sim.items()}, "TV", round(tv, 2), flush=True)
    best = min(out["runs"], key=lambda r: r["total_variation_vs_observed"])
    out["best_run"] = best
    out["observed_line"] = obs
    save_json(out, "results/submission_explore.json")
    print("observed", {k: round(v, 2) for k, v in obs.items()}, "late share", round(late, 2))
    print("best", best)
