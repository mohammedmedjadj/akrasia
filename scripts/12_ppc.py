"""Step 12: generative posterior predictive check (model v2).

For each module and model, simulate students whose parameters are drawn from the module's fitted
empirical-Bayes population distribution (app/priors.npz), with the module's κ, weekday bias and
real window lengths, and compare their mean effort by days-to-deadline with the observed curve
(Figure 3). Also reports the RMSE between predicted and observed curves and the amplitude of the
weekly cycle in both. Outputs: results/ppc_effort_by_tau.csv, results/ppc_summary.json,
figures/fig3_ppc.{pdf,png}.
"""
import json

import numpy as np
import polars as pl

from akrasia import plots
from akrasia.agents import ALL_MODELS, log_policy, reward_saturating, simulate
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.policy_tables import grid

N_SIM = 3000

if __name__ == "__main__":
    cfg = load_config("models")
    T, e_max, c = cfg["t_max"], cfg["e_max"], float(cfg["grid"]["c"]["lo"])
    rng = np.random.default_rng(cfg["seed"] + 3)
    priors = np.load(path("app/priors.npz"))
    wb = json.loads(path("results/weekday_bias.json").read_text())
    urg_priors = {}
    up = path("data/cache/fits_urg")
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    rows = []
    for mod in sorted(traj["code_module"].unique().to_list()):
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        bias = np.asarray(wb[mod])[np.arange(T) % 7]
        R = reward_saturating(np.arange(e_max + 1), kappa)
        # observed mean effort by τ
        E = np.full((sub.height, T), np.nan)
        for i, s in enumerate(sub["effort"].to_list()):
            a = np.asarray(s, dtype=float)[::-1]
            E[i, : a.size] = a
        obs = np.nanmean(E, 0)
        H_pool = sub["H"].to_numpy()
        for m in ALL_MODELS:
            key = f"{mod}_{m}"
            if key not in priors.files:
                continue
            gr = grid(m, cfg)
            pi = priors[key].astype(np.float64)
            idx = rng.choice(pi.size, size=N_SIM, p=pi / pi.sum())
            lp = log_policy(m, gr["disc"][idx], c, gr["lam"][idx], R, T, f=gr["f"][idx], delta=gr["delta"][idx], bias=bias)
            H = rng.choice(H_pool, size=N_SIM)
            acts = simulate(lp, H, rng).astype(float)
            P = np.full((N_SIM, T), np.nan)
            for i in range(N_SIM):
                P[i, : H[i]] = acts[i, : H[i]][::-1]
            pred = np.nanmean(P, 0)
            for tau in range(T):
                rows.append({"code_module": mod, "model": m, "tau": tau, "observed": float(obs[tau]),
                             "predicted": float(pred[tau]), "n_days": float(np.sum(~np.isnan(E[:, tau])))})
    ppc = pl.DataFrame(rows)
    ppc.write_csv(path("results/ppc_effort_by_tau.csv"))
    summ = {}
    for m in sorted(ppc["model"].unique().to_list()):
        g = ppc.filter(pl.col("model") == m)
        w = g["n_days"].to_numpy()
        err = g["predicted"].to_numpy() - g["observed"].to_numpy()
        last = g.filter(pl.col("tau") <= 2)
        summ[m] = {"rmse_weighted": float(np.sqrt(np.sum(w * err ** 2) / w.sum())),
                   "mean_pred_last3": float((last["predicted"] * last["n_days"]).sum() / last["n_days"].sum()),
                   "mean_obs_last3": float((last["observed"] * last["n_days"]).sum() / last["n_days"].sum())}
    save_json({"n_sim_per_module_model": N_SIM, "models": summ}, "results/ppc_summary.json")
    plots.fig3_ppc_v2(ppc, path("figures"))
    print(json.dumps(summ, indent=1))
