"""Step 37: is β recoverable in the regime where the real data put the joint agent? (model v3b; A13.1)

In every module, students are simulated from the module's FITTED v3b QHN population
(results/priors_v3b.npz) with the module's κ, weekday bias, background distribution and window lengths,
6 windows each (the OULAD median), then refitted by EB on the same grid using (a) effort and submission
decisions, (b) effort only. Reported per module: Pearson r between true and posterior-mean β (and other
parameters), true vs recovered share of β < 1 (mean of 2 replicates). Resumable per module.
Compare with v2 (results/data_design.json, fitted DDD QHN population, 6 windows: effort only).
Output: results/recovery_v3b_fitted.json ("modules"; "mean" keeps the DDD entry for continuity).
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

N, NW, REPS = 1500, 6, 2

def recover_module(mod, cfg3, traj_all, pri, rng_seed):
    T, e_max, c = cfg3["t_max"], cfg3["e_max"], cfg3["c"]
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
            for k, key, f in (("beta", "disc", lambda v: v), ("omega", "omega", lambda v: v),
                              ("log_f", "f", lambda v: np.log(v + 1e-3)), ("log_lam", "lam", np.log),
                              ("log_1m_delta", "delta", lambda v: np.log(1 - v + 1e-3))):
                tv, ev = f(gr[key][idx]), post @ f(gr[key])
                r[k] = float(np.corrcoef(tv, ev)[0, 1]) if tv.std() > 0 and ev.std() > 0 else float("nan")
            r["true_share_beta_lt_1"] = float(np.mean(gr["disc"][idx] < 0.999))
            r["recovered_share_beta_lt_1"] = float(np.mean(post @ (gr["disc"] < 0.999)))
            res[label] = r
            del ll, post
        reps.append(res)
    mean = {lab: {k: float(np.mean([r[lab][k] for r in reps])) for k in reps[0][lab]} for lab in ("joint", "effort_only")}
    return {"replicates": reps, "mean": mean}


if __name__ == "__main__":
    import json
    cfg3 = yaml.safe_load(path("configs/models_v3b.yaml").read_text())
    traj_all = pl.read_parquet(path("data/processed/trajectories.parquet"))
    pri = np.load(path("results/priors_v3b.npz"))
    outp = path("results/recovery_v3b_fitted.json")
    out = json.loads(outp.read_text()) if outp.exists() else {}
    out.update(n_students=N, n_windows=NW)
    out.setdefault("modules", {})
    for mod in sorted(traj_all["code_module"].unique().to_list()):
        if mod in out["modules"]:
            continue
        # DDD keeps the seeds of the first (session-4) run, so its numbers are unchanged
        seed = [cfg3["seed"], 37] if mod == "DDD" else [cfg3["seed"], 37, sum(map(ord, mod))]
        out["modules"][mod] = recover_module(mod, cfg3, traj_all, pri, seed)
        save_json(out, "results/recovery_v3b_fitted.json")
        print(mod, {lab: {k: round(v, 3) for k, v in out["modules"][mod]["mean"][lab].items()} for lab in ("joint", "effort_only")},
              flush=True)
    out["module"], out["mean"] = "DDD", out["modules"]["DDD"]["mean"]
    out["replicates"] = out["modules"]["DDD"]["replicates"]
    dd = path("results/data_design.json")
    if dd.exists():
        out["v2_reference_beta_r_6_windows"] = json.loads(dd.read_text())["designs"]["6"]["individual_recovery_QHN"]["beta"]
    jb = {m: v["mean"]["joint"]["beta"] for m, v in out["modules"].items()}
    eb = {m: v["mean"]["effort_only"]["beta"] for m, v in out["modules"].items()}
    out["summary"] = {"joint_beta_r": jb, "effort_only_beta_r": eb,
                      "n_modules_joint_r_ge_0.6": sum(v >= 0.6 for v in jb.values()),
                      "n_modules_joint_gt_effort": sum(jb[m] > eb[m] for m in jb),
                      "modules_usable_for_individual_beta": sorted(m for m, v in jb.items() if v >= 0.6)}
    out["prereg_A13_1"] = {"r_ge_0.6_in_5_of_7": out["summary"]["n_modules_joint_r_ge_0.6"] >= 5,
                           "joint_gt_effort_in_all": out["summary"]["n_modules_joint_gt_effort"] == len(jb)}
    save_json(out, "results/recovery_v3b_fitted.json")
    print(out["summary"], out["prereg_A13_1"])
