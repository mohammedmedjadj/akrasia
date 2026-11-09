"""Step 37: is β recoverable in the regime where the real data put the joint agent? (model v3b)

Students of module DDD are simulated from the FITTED v3b QHN population (results/priors_v3b.npz) with
DDD's κ, weekday bias, background distribution and window lengths, 6 windows each (the OULAD median),
then refitted by EB on the same grid using (a) effort and submission decisions, (b) effort only.
Reported: Pearson r between true and posterior-mean β (and other parameters), true vs recovered share of
β < 1. Compare with v2 (results/data_design.json, fitted DDD QHN population, 6 windows: effort only).
Output: results/recovery_v3b_fitted.json.
"""
import numpy as np
import polars as pl
import yaml

from akrasia.agents import reward_saturating
from akrasia.compare import units_for_module
from akrasia.config import path
from akrasia.data import save_json
from akrasia.fit import loglik
from akrasia.hierarchical import npmle, posterior
from akrasia.stopfit import count_matrices, table_stop
from akrasia.stopping import log_policy_stop, simulate_stop
from akrasia.weekday import weekday_bias

MODULE, N, NW, REPS = "DDD", 1500, 6, 2

if __name__ == "__main__":
    cfg3 = yaml.safe_load(path("configs/models_v3b.yaml").read_text())
    T, e_max, c = cfg3["t_max"], cfg3["e_max"], cfg3["c"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == MODULE)
    kappa = float(traj["total_effort"].median())
    bias = weekday_bias(units_for_module(traj)[0], T)
    pri = np.load(path("results/priors_v3b.npz"))
    bg = pri[f"background_{MODULE}"][np.arange(T) % 7]
    R = reward_saturating(np.arange(e_max + 1), kappa)
    joint, marg, gr = table_stop("QHN", kappa, cfg3, bias=bias, background=bg)
    pi = pri[f"{MODULE}_QHN"].astype(np.float64)
    pi /= pi.sum()
    out = {"module": MODULE, "n_students": N, "n_windows": NW, "replicates": []}
    for rep in range(REPS):
        rng = np.random.default_rng([cfg3["seed"], 37, rep])
        idx = rng.choice(pi.size, size=N, p=pi)
        lp = log_policy_stop("QHN", gr["disc"][idx], c, gr["lam"][idx], R, T, f=gr["f"][idx], delta=gr["delta"][idx],
                             h=gr["h"][idx], lam_s=gr["lam_s"][idx], bias=bias, omega=gr["omega"][idx], background=bg)
        ids, seqs, rels, subs, Hs = [], [], [], [], []
        for _ in range(NW):
            H = rng.choice(traj["H"].to_numpy(), size=N)
            acts, sd = simulate_stop(lp, H, rng)
            for i in range(N):
                ids.append(i)
                seqs.append(acts[i, : sd[i] + 1].tolist() + [0] * (H[i] - 1 - sd[i]))
                rels.append(int(sd[i] - (H[i] - 1)))
                subs.append(True)
                Hs.append(int(H[i]))
        del lp
        Nj, Nm = count_matrices(np.array(ids), seqs, rels, subs, Hs, N, T, e_max)
        res = {}
        for label, M, tab in (("joint", Nj, joint), ("effort_only", Nm, marg)):
            ll = loglik(M, tab)
            post = posterior(ll, npmle(ll)[0])
            r = {}
            for k, f in (("beta", lambda v: v), ("omega", lambda v: v), ("log_f", lambda v: np.log(v + 1e-3)),
                         ("log_lam", np.log), ("log_1m_delta", lambda v: np.log(1 - v + 1e-3))):
                key = {"beta": "disc", "omega": "omega", "log_f": "f", "log_lam": "lam", "log_1m_delta": "delta"}[k]
                tv, ev = f(gr[key][idx]), post @ f(gr[key])
                r[k] = float(np.corrcoef(tv, ev)[0, 1]) if tv.std() > 0 and ev.std() > 0 else float("nan")
            r["true_share_beta_lt_1"] = float(np.mean(gr["disc"][idx] < 0.999))
            r["recovered_share_beta_lt_1"] = float(np.mean(post @ (gr["disc"] < 0.999)))
            res[label] = r
            del ll, post
        out["replicates"].append(res)
        print(rep, res, flush=True)
    out["mean"] = {lab: {k: float(np.mean([r[lab][k] for r in out["replicates"]])) for k in out["replicates"][0][lab]}
                   for lab in ("joint", "effort_only")}
    dd = path("results/data_design.json")
    if dd.exists():
        import json
        out["v2_reference_beta_r_6_windows"] = json.loads(dd.read_text())["designs"]["6"]["individual_recovery_QHN"]["beta"]
    save_json(out, "results/recovery_v3b_fitted.json")
    print(out["mean"])
