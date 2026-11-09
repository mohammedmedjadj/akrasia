"""Step 57: interim deadlines for the free-precision joint agents (prereg A17.7; protocol of step 47 with the
fitted QHNcs and EXPcs populations, whose c and λ_s are drawn with the other parameters). Below, step 47.

Step 47: Experiment 4 in the planning regime — interim deadlines for the joint-model agents (prereg A13.5).

SIMULATION ONLY (CLAUDE.md §1.3). Agents are drawn from each module's fitted v3b populations (β-δ, and
exponential for contrast) and given a 35-day task with one deadline (S0) or three evenly spaced deadlines
(S2). As in Experiment 4, segment j of length L_j carries reward w_j (1 − exp(−E_j / (κ w_j))) with
w_j = L_j / H; here each segment also has its own submission decision (the agent hands the part in when it
chooses, at the latest on its deadline), background activity and the module's weekday rhythm. Effort
counted toward a part is the effort observed until that part is handed in (as in the fitted model).
Outcomes per agent (mean over runs): final reward, completion (≥ 80 % of the maximum), share of effort in
the last 3 days before each deadline, days between hand-in and deadline.
Output: results/exp4_free_lam_s.json (no figure; fig15 shows step 47).
"""
import numpy as np
import polars as pl
import yaml
from scipy import stats

from akrasia.agents import reward_saturating
from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.simulate import even_segments
from akrasia.stopfit import grid_stop
from akrasia.stopping import EFFORT_OF, N_ACT, SUBMIT_OF, log_policy_stop
from akrasia.weekday import weekday_bias

N_AGENTS, N_RUNS = 1000, 60


def run(model, th, kappa, H, segs, bias7, bg7, rng):
    """Per-agent mean outcomes over N_RUNS for one schedule."""
    n = th["disc"].size
    reward = np.zeros((n, N_RUNS))
    last = np.zeros((n, N_RUNS))
    total = np.zeros((n, N_RUNS))
    early = []
    end = 0
    for L in segs:
        end += L
        w = L / H
        e_max = 105
        R = w * reward_saturating(np.arange(e_max + 1), kappa * w)
        off = (np.arange(L) + (H - end)) % 7                     # weekday class of each segment day (τ_seg)
        lp = log_policy_stop(model, th["disc"], th["c"], th["lam"], R, L, f=th["f"], delta=th["delta"], h=th["h"],
                             lam_s=th["lam_s"], bias=np.asarray(bias7)[off], omega=th["omega"],
                             background=np.asarray(bg7)[off], dtype=np.float64)
        cum = np.cumsum(np.exp(lp), axis=-1)
        del lp
        for k in range(N_RUNS):
            E = np.zeros(n, dtype=np.int64)
            alive = np.ones(n, dtype=bool)
            lastk = np.zeros(n)
            sub_tau = np.zeros(n)
            for d in range(L):
                tau = L - 1 - d
                u = rng.random(n)[:, None]
                a = np.minimum((u > cum[np.arange(n), tau, E]).sum(-1), N_ACT - 1)
                e = np.where(alive, EFFORT_OF[a], 0)
                E = np.minimum(E + e, e_max)
                if tau <= 2:
                    lastk += e
                s = alive & (SUBMIT_OF[a] == 1)
                sub_tau[s] = tau
                alive &= ~s
            reward[:, k] += R[E]
            last[:, k] += lastk
            total[:, k] += E
            early.append(sub_tau)
        del cum
    share = np.where(total > 0, last / np.maximum(total, 1), np.nan)
    return {"reward": reward.mean(1), "completion": (reward >= 0.8).mean(1),
            "last3_share": np.nanmean(np.where(np.isnan(share), np.nan, share), axis=1),
            "days_early": float(np.mean(early))}


if __name__ == "__main__":
    cfgs = {"QHN": yaml.safe_load(path("configs/models_v3bcs_qhn.yaml").read_text()),
            "EXP": yaml.safe_load(path("configs/models_v3bcs.yaml").read_text())}
    cfg3 = cfgs["QHN"]
    cfg_s = load_config("simulate")
    H = cfg_s["horizon"]
    pris = {"QHN": np.load(path("results/priors_v3bcsq.npz")), "EXP": np.load(path("results/priors_v3bcs.npz"))}
    pri = pris["QHN"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    out = {"n_agents_per_module": N_AGENTS, "n_runs": N_RUNS, "H": H, "modules": {}}
    rows = []
    for mod in sorted(traj["code_module"].unique().to_list()):
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        bias7 = weekday_bias(units_for_module(sub)[0], cfg3["t_max"])[:7]
        bg7 = pri[f"background_{mod}"]
        for model in ("QHN", "EXP"):
            rng = np.random.default_rng([cfg3["seed"], 57, sum(map(ord, mod)), len(model)])
            gr = grid_stop(model, cfgs[model])
            pi = pris[model][f"{mod}_{model}"].astype(np.float64)
            pi /= pi.sum()
            idx = rng.choice(pi.size, size=N_AGENTS, p=pi)
            th = {k: gr[k][idx] for k in ("disc", "delta", "c", "f", "lam", "h", "lam_s", "omega")}
            r0 = run(model, th, kappa, H, even_segments(H, 1), bias7, bg7, rng)
            r2 = run(model, th, kappa, H, even_segments(H, 3), bias7, bg7, rng)
            benefit = r2["reward"] - r0["reward"]
            res = {"mean_reward_S0": float(r0["reward"].mean()), "mean_reward_S2": float(r2["reward"].mean()),
                   "completion_S0": float(r0["completion"].mean()), "completion_S2": float(r2["completion"].mean()),
                   "last3_share_S0": float(np.nanmean(r0["last3_share"])), "last3_share_S2": float(np.nanmean(r2["last3_share"])),
                   "days_early_S0": r0["days_early"], "days_early_S2": r2["days_early"],
                   "mean_benefit": float(benefit.mean()), "share_agents_benefit": float((benefit > 0).mean())}
            if model == "QHN":
                res["spearman_beta_benefit"] = float(stats.spearmanr(th["disc"], benefit).statistic)
                rows.append(pl.DataFrame({"module": mod, "beta": th["disc"], "benefit": benefit}))
            out["modules"].setdefault(mod, {})[model] = res
            print(mod, model, {k: round(v, 3) for k, v in res.items()}, flush=True)
        save_json(out, "results/exp4_free_lam_s.json")
    allq = pl.concat(rows)
    out["pooled_QHN"] = {"spearman_beta_benefit": float(stats.spearmanr(allq["beta"], allq["benefit"]).statistic),
                         "benefit_by_beta": allq.with_columns(b=pl.col("beta").round(1)).group_by("b").agg(
                             pl.col("benefit").mean(), pl.len()).sort("b").to_dicts()}
    q = {m: v["QHN"]["mean_benefit"] for m, v in out["modules"].items()}
    out["n_modules_QHN_benefit_positive"] = sum(v > 0 for v in q.values())
    out["prereg_A17_7"] = {"benefit_in_5_of_7": out["n_modules_QHN_benefit_positive"] >= 5,
                           "spearman_beta_benefit_negative": out["pooled_QHN"]["spearman_beta_benefit"] < 0}
    save_json(out, "results/exp4_free_lam_s.json")
    print(out["n_modules_QHN_benefit_positive"], out["pooled_QHN"]["spearman_beta_benefit"], out["prereg_A17_7"])
