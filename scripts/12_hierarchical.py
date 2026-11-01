"""Step 12: hierarchical (empirical-Bayes) model per module × model, held-out comparison with the
grid MLE, posterior predictive check of the last-minute rush, population priors for the demo.

Outputs: results/hierarchical_summary.json, results/hier_estimates.parquet,
results/ppc_effort_by_tau.csv, app/priors.npz, figures/fig3_ppc.{pdf,png}.
"""
import time

import numpy as np
import polars as pl
import scipy.sparse as sp

from akrasia import hierarchical as hb
from akrasia import plots
from akrasia.agents import MODELS
from akrasia.compare import multinomial_baseline, multinomial_baseline_eb, units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.fit import count_matrix, grid_mle, loglik
from akrasia.policy_tables import table

if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config("models")
    T, e_max = cfg["t_max"], cfg["e_max"]
    n_e = e_max + 1
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    summary, est_rows, ppc_rows, priors = {"modules": {}}, [], [], {}
    for mod in sorted(traj["code_module"].unique().to_list()):
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        t, units = units_for_module(sub)
        n = units.height
        N = {}
        for s in ("fit", "test"):
            x = t.filter(pl.col("split") == s)
            N[s] = count_matrix(x["unit"].to_numpy(), x["effort"].to_list(), n, T, e_max)
        N_all = N["fit"] + N["test"]
        # state visits (τ, E) without the action dimension
        Nc = N_all.tocoo()
        S = sp.coo_matrix((Nc.data, (Nc.row, Nc.col // 4)), shape=(n, T * n_e)).tocsr()
        obs = np.zeros(T)
        np.add.at(obs, (Nc.col // 4) // n_e, Nc.data * (Nc.col % 4))
        days = np.asarray(N["test"].sum(1)).ravel()
        has_test = days > 0
        summary["modules"][mod] = {"n_units": n, "kappa": kappa}
        for m in MODELS:
            tab, gr = table(m, kappa, cfg)
            llf, llt = loglik(N["fit"], tab), loglik(N["test"], tab)
            # held-out: MLE vs EB (prior estimated on fit windows only)
            best, _ = grid_mle(llf)
            mle_test = llt[np.arange(n), best]
            pi_fit, _ = hb.npmle(llf)
            eb_test = hb.posterior_predictive_ll(llf, llt, pi_fit)
            # full-data population prior and posterior means
            llfull = llf + llt
            pi, hist = hb.npmle(llfull)
            post = hb.posterior(llfull, pi)
            disc_tr = {"EXP": lambda v: np.log(np.maximum(1 - v, 1e-6)), "HYP": np.log}.get(m, lambda v: v)
            pm = {"disc_tr": post @ disc_tr(gr["disc"]), "log_f": post @ np.log(gr["f"] + 1e-4),
                  "log_lam": post @ np.log(gr["lam"])}
            est_rows.append(units.select("code_module", "code_presentation", "id_student").with_columns(
                model=pl.lit(m), **{f"eb_{k}": v for k, v in pm.items()}))
            priors[f"{mod}_{m}"] = pi.astype(np.float32)
            sup = pi > 1e-8 * pi.max()                     # population support (EM sets most weights to ~0)
            pred_eb = hb.expected_effort_by_tau(S, tab[sup], post[:, sup], T, n_e)
            visits = np.asarray(S.sum(0)).ravel().reshape(T, n_e).sum(1)
            for tau in range(T):
                if visits[tau] > 0:
                    ppc_rows.append({"code_module": mod, "model": m, "tau": tau, "observed": obs[tau] / visits[tau],
                                     "predicted_eb": pred_eb[tau] / visits[tau], "n_days": float(visits[tau])})
            summary["modules"][mod][m] = {
                "heldout_ll_per_day_mle": float(mle_test[has_test].sum() / days[has_test].sum()),
                "heldout_ll_per_day_eb": float(eb_test[has_test].sum() / days[has_test].sum()),
                "share_units_eb_better": float(np.mean(eb_test[has_test] > mle_test[has_test])),
                "n_grid_points_with_weight_gt_1pct": int((pi > 0.01).sum()),
                "em_iterations": len(hist),
            }
            del tab, llf, llt, llfull, post
            print(mod, m, summary["modules"][mod][m], f"{time.time() - t0:.0f}s", flush=True)
    tot = {}
    for m in MODELS:
        for k in ("mle", "eb"):
            num = sum(summary["modules"][mod][m][f"heldout_ll_per_day_{k}"] * summary["modules"][mod]["n_units"]
                      for mod in summary["modules"])
            tot[f"{m}_{k}_unit_weighted"] = num / sum(summary["modules"][mod]["n_units"] for mod in summary["modules"])
    base = multinomial_baseline(traj)
    for mod in summary["modules"]:
        b = base.filter((pl.col("code_module") == mod) & (pl.col("days_test") > 0))
        summary["modules"][mod]["BASE_heldout_ll_per_day"] = float(b["ll_test"].sum() / b["days_test"].sum())
    base_eb = multinomial_baseline_eb(traj)
    for mod in summary["modules"]:
        b = base_eb.filter((pl.col("code_module") == mod) & (pl.col("days_test") > 0))
        summary["modules"][mod]["BASE_EB_heldout_ll_per_day"] = float(b["ll_test"].sum() / b["days_test"].sum())
    tot["BASE_EB_unit_weighted"] = sum(summary["modules"][mod]["BASE_EB_heldout_ll_per_day"] * summary["modules"][mod]["n_units"]
                                       for mod in summary["modules"]) / sum(summary["modules"][mod]["n_units"] for mod in summary["modules"])
    tot["BASE_unit_weighted"] = sum(summary["modules"][mod]["BASE_heldout_ll_per_day"] * summary["modules"][mod]["n_units"]
                                    for mod in summary["modules"]) / sum(summary["modules"][mod]["n_units"] for mod in summary["modules"])
    summary["overall"] = tot
    save_json(summary, "results/hierarchical_summary.json")
    pl.concat(est_rows).write_parquet(path("results/hier_estimates.parquet"), compression="zstd")
    ppc = pl.DataFrame(ppc_rows)
    ppc.write_csv(path("results/ppc_effort_by_tau.csv"))
    path("app").mkdir(exist_ok=True)
    np.savez_compressed(path("app/priors.npz"), **priors)
    plots.fig3_ppc(ppc, path("figures"))
    print(f"done in {time.time() - t0:.0f}s")
