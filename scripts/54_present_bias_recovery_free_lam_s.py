"""Step 54: population-level model recovery with a free submission precision (prereg A17.3; step 40 with the
A17 agents QHNcs and EXPcs, both with c and λ_s free).

For each module: students simulated from the fitted EXPcs and QHNcs populations (module κ, weekday
bias, background distribution and window lengths; 6 windows), both models fitted on odd windows (EB),
held-out joint log-likelihood on even windows summed over students, share of 1,000 bootstrap resamples
in which QHNcs wins. Resumable per module. Output: results/present_bias_recovery_free_lam_s.json.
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
from akrasia.hierarchical import npmle, posterior_predictive_ll
from akrasia.stopfit import count_matrices, table_stop
from akrasia.stopping import log_policy_stop, simulate_stop
from akrasia.weekday import weekday_bias

N, NW = 1000, 6

if __name__ == "__main__":
    cfg_b = yaml.safe_load(path("configs/models_v3bcs_qhn.yaml").read_text())
    cfg_c = yaml.safe_load(path("configs/models_v3bcs.yaml").read_text())
    pb, pc_ = np.load(path("results/priors_v3bcsq.npz")), np.load(path("results/priors_v3bcs.npz"))
    traj_all = pl.read_parquet(path("data/processed/trajectories.parquet"))
    outp = path("results/present_bias_recovery_free_lam_s.json")
    out = json.loads(outp.read_text()) if outp.exists() else {"n_students": N, "n_windows": NW, "modules": {}}
    T, e_max = cfg_b["t_max"], cfg_b["e_max"]
    for mod in sorted(traj_all["code_module"].unique().to_list()):
        if mod in out["modules"]:
            continue
        rng = np.random.default_rng([cfg_b["seed"], 54, sum(map(ord, mod))])
        traj = traj_all.filter(pl.col("code_module") == mod)
        kappa = float(traj["total_effort"].median())
        bias = weekday_bias(units_for_module(traj)[0], T)
        bg = pb[f"background_{mod}"][np.arange(T) % 7]
        R = reward_saturating(np.arange(e_max + 1), kappa)
        # "EXPc" is EXPcs here (key names kept as in step 40)
        specs = {"QHN": ("QHN", cfg_b, pb[f"{mod}_QHN"]), "EXPc": ("EXP", cfg_c, pc_[f"{mod}_EXP"])}
        tabs = {name: table_stop(m, kappa, cfg, bias=bias, background=bg)[0::2] for name, (m, cfg, _) in specs.items()}
        res = {}
        for gen, (m, _cfg, pri) in specs.items():
            gr = tabs[gen][1]
            pi = pri.astype(np.float64)
            pi /= pi.sum()
            idx = rng.choice(pi.size, size=N, p=pi)
            lp = log_policy_stop(m, gr["disc"][idx], gr["c"][idx], gr["lam"][idx], R, T, f=gr["f"][idx],
                                 delta=gr["delta"][idx], h=gr["h"][idx], lam_s=gr["lam_s"][idx], bias=bias,
                                 omega=gr["omega"][idx], background=bg)
            ids, seqs, rels, Hs, wins = [], [], [], [], []
            for w in range(NW):
                H = rng.choice(traj["H"].to_numpy(), size=N)
                acts, sd = simulate_stop(lp, H, rng)
                for i in range(N):
                    ids.append(i)
                    seqs.append(acts[i, : sd[i] + 1].tolist() + [0] * (H[i] - 1 - sd[i]))
                    rels.append(int(sd[i] - (H[i] - 1)))
                    Hs.append(int(H[i]))
                    wins.append(w)
            del lp
            ids, wins = np.array(ids), np.array(wins)
            mats = {}
            for s, sel in (("fit", wins % 2 == 0), ("test", wins % 2 == 1)):
                mats[s] = count_matrices(ids[sel], [x for x, k in zip(seqs, sel) if k], [x for x, k in zip(rels, sel) if k],
                                         [True] * int(sel.sum()), [x for x, k in zip(Hs, sel) if k], N, T, e_max)[0]
            pp = {}
            for name in specs:
                llf, llt = loglik(mats["fit"], tabs[name][0]), loglik(mats["test"], tabs[name][0])
                pp[name] = posterior_predictive_ll(llf, llt, npmle(llf)[0])
            d = pp["QHN"] - pp["EXPc"]
            boot = np.array([d[rng.integers(0, N, N)].sum() for _ in range(1000)])
            res[f"{gen}_generated"] = {"QHN_minus_EXPc_total": float(d.sum()), "share_resamples_QHN_wins": float(np.mean(boot > 0))}
        del tabs
        out["modules"][mod] = res
        save_json(out, "results/present_bias_recovery_free_lam_s.json")
        print(mod, res, flush=True)
    mods = out["modules"]
    # real data, per module: held-out joint log-likelihood per day, QHNcs − EXPcs
    keys = ["code_module", "code_presentation", "id_student"]
    q = pl.read_parquet(path("results/fits_v3bcsq.parquet")).filter(pl.col("model") == "QHN")
    e = pl.read_parquet(path("results/fits_v3bcs.parquet")).filter(pl.col("model") == "EXP")
    j = (q.select(keys + ["n_windows", "days_test", pl.col("eb_ll_test_joint").alias("qj")])
         .join(e.select(keys + [pl.col("eb_ll_test_joint").alias("cj")]), on=keys)
         .filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0)))
    real = j.group_by("code_module").agg(((pl.col("qj") - pl.col("cj")).sum() / pl.col("days_test").sum()).alias("d")).sort("code_module")
    out["real_QHN_minus_EXPc_joint_per_day_by_module"] = dict(zip(real["code_module"].to_list(), real["d"].to_list()))
    out["n_modules_real_QHN_better"] = int((real["d"] > 0).sum())
    out["max_false_alarm"] = max(v["EXPc_generated"]["share_resamples_QHN_wins"] for v in mods.values())
    out["min_power"] = min(v["QHN_generated"]["share_resamples_QHN_wins"] for v in mods.values())
    out["n_modules_false_alarm_le_10pct"] = sum(v["EXPc_generated"]["share_resamples_QHN_wins"] <= 0.10 for v in mods.values())
    out["prereg_A17_3"] = {"false_alarm_le_10pct_in_all": out["n_modules_false_alarm_le_10pct"] == len(mods),
                           "claim_withdrawn": len(mods) - out["n_modules_false_alarm_le_10pct"] >= 4}
    save_json(out, "results/present_bias_recovery_free_lam_s.json")
    print({k: out[k] for k in ("max_false_alarm", "min_power", "n_modules_false_alarm_le_10pct",
                               "real_QHN_minus_EXPc_joint_per_day_by_module", "n_modules_real_QHN_better")})
