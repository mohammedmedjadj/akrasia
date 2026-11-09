"""Step 53: is β still recoverable when the submission precision λ_s is free? (prereg A17.2)

With h = 0, β and λ_s enter the submission decisions only through their product, so the A13.1 recovery
(step 37, λ_s fixed at its true value) may owe its success to the fixed λ_s. Same protocol as step 37, in the
QHNcs fitted regime: in every module, 1,500 students simulated from the module's fitted QHNcs population
(results/priors_v3bcsq.npz; κ, weekday bias, background, window lengths from the module; 6 windows each),
refitted by EB on the same grid from (a) effort and submission decisions, (b) effort only; 2 replicates.
Reported per module: Pearson r between true and posterior-mean parameter (β, log λ_s, log c, ω, log f,
log λ, log(1 − δ)) and between true and recovered β·λ_s. Resumable per module.
Output: results/recovery_free_lam_s.json.
"""
import json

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

N, NW, REPS = 1500, 6, 2
CFG, TAG = "configs/models_v3bcs_qhn.yaml", "v3bcsq"
TRANSFORMS = (("beta", "disc", lambda v: v), ("log_lam_s", "lam_s", np.log), ("log_c", "c", np.log),
              ("omega", "omega", lambda v: v), ("log_f", "f", lambda v: np.log(v + 1e-3)),
              ("log_lam", "lam", np.log), ("log_1m_delta", "delta", lambda v: np.log(1 - v + 1e-3)))


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def recover_module(mod, cfg3, traj_all, pri, rng_seed):
    T, e_max = cfg3["t_max"], cfg3["e_max"]
    traj = traj_all.filter(pl.col("code_module") == mod)
    kappa = float(traj["total_effort"].median())
    bias = weekday_bias(units_for_module(traj)[0], T)
    bg = pri[f"background_{mod}"][np.arange(T) % 7]
    R = reward_saturating(np.arange(e_max + 1), kappa)
    joint, marg, gr = table_stop("QHN", kappa, cfg3, bias=bias, background=bg)
    pi = pri[f"{mod}_QHN"].astype(np.float64)
    pi /= pi.sum()
    reps = []
    for rep in range(REPS):
        rng = np.random.default_rng(rng_seed + [rep])
        idx = rng.choice(pi.size, size=N, p=pi)
        lp = log_policy_stop("QHN", gr["disc"][idx], gr["c"][idx], gr["lam"][idx], R, T, f=gr["f"][idx],
                             delta=gr["delta"][idx], h=gr["h"][idx], lam_s=gr["lam_s"][idx], bias=bias,
                             omega=gr["omega"][idx], background=bg)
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
            r = {k: corr(f(gr[key][idx]), post @ f(gr[key])) for k, key, f in TRANSFORMS}
            prod = np.log(gr["disc"] * gr["lam_s"])
            r["log_beta_x_lam_s"] = corr(prod[idx], post @ prod)
            r["true_share_beta_lt_1"] = float(np.mean(gr["disc"][idx] < 0.999))
            r["recovered_share_beta_lt_1"] = float(np.mean(post @ (gr["disc"] < 0.999)))
            res[label] = r
            del ll, post
        reps.append(res)
    mean = {lab: {k: float(np.mean([r[lab][k] for r in reps])) for k in reps[0][lab]} for lab in ("joint", "effort_only")}
    return {"replicates": reps, "mean": mean}


if __name__ == "__main__":
    cfg3 = yaml.safe_load(path(CFG).read_text())
    traj_all = pl.read_parquet(path("data/processed/trajectories.parquet"))
    pri = np.load(path(f"results/priors_{TAG}.npz"))
    outp = path("results/recovery_free_lam_s.json")
    out = json.loads(outp.read_text()) if outp.exists() else {}
    out.update(n_students=N, n_windows=NW, config=CFG)
    out.setdefault("modules", {})
    for mod in sorted(traj_all["code_module"].unique().to_list()):
        if mod in out["modules"]:
            continue
        out["modules"][mod] = recover_module(mod, cfg3, traj_all, pri, [cfg3["seed"], 53, sum(map(ord, mod))])
        save_json(out, "results/recovery_free_lam_s.json")
        print(mod, {lab: {k: round(v, 3) for k, v in out["modules"][mod]["mean"][lab].items()}
                    for lab in ("joint", "effort_only")}, flush=True)
    jb = {m: v["mean"]["joint"]["beta"] for m, v in out["modules"].items()}
    eb = {m: v["mean"]["effort_only"]["beta"] for m, v in out["modules"].items()}
    ref = json.loads(path("results/recovery_v3b_fitted.json").read_text())["summary"]["joint_beta_r"]
    out["summary"] = {"joint_beta_r": jb, "effort_only_beta_r": eb, "fixed_lam_s_joint_beta_r": ref,
                      "joint_log_lam_s_r": {m: v["mean"]["joint"]["log_lam_s"] for m, v in out["modules"].items()},
                      "joint_log_beta_x_lam_s_r": {m: v["mean"]["joint"]["log_beta_x_lam_s"] for m, v in out["modules"].items()},
                      "n_modules_joint_r_ge_0.6": sum(v >= 0.6 for v in jb.values()),
                      "joint_beta_r_min": min(jb.values()), "joint_beta_r_max": max(jb.values()),
                      "effort_beta_r_min": min(eb.values()), "effort_beta_r_max": max(eb.values())}
    out["prereg_A17_2"] = {"r_ge_0.6_in_5_of_7": out["summary"]["n_modules_joint_r_ge_0.6"] >= 5}
    save_json(out, "results/recovery_free_lam_s.json")
    print(out["summary"], out["prereg_A17_2"])
