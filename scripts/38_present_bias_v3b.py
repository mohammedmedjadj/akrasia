"""Step 38: is the v3b QHN advantage present bias or a cost-scale artefact? (prereg A11)

1. Real data: held-out joint and effort-only log-likelihood of v3b QHN vs the EXPc control (EXP with a
   free quadratic effort cost; results/fits_v3bc.parquet), paired bootstrap over students.
2. Population-level model recovery in the fitted regime (module DDD): students simulated from the fitted
   EXPc and QHN populations (6 windows), both models fitted on odd windows (EB), held-out joint
   log-likelihood on even windows summed over students; share of bootstrap resamples won by each model.
Decision rule (A11): supported iff the real-data CI excludes 0 in favour of QHN AND EXPc-generated
populations are attributed to EXPc in ≥ 90 % of resamples.
Output: results/present_bias_v3b.json.
"""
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

KEYS = ["code_module", "code_presentation", "id_student"]
MODULE, N, NW = "DDD", 1500, 6


def paired(a, b, days, rng, n_boot=2000):
    d = a - b
    idx = (rng.integers(0, d.size, d.size) for _ in range(n_boot))
    boot = np.array([d[i].sum() / days[i].sum() for i in idx])
    return {"diff_ll_per_day": float(d.sum() / days.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "share_students_qhn_better": float(np.mean(d > 0))}


if __name__ == "__main__":
    cfg_b = yaml.safe_load(path("configs/models_v3b.yaml").read_text())
    cfg_c = yaml.safe_load(path("configs/models_v3bc.yaml").read_text())
    rng = np.random.default_rng([cfg_b["seed"], 38])
    q = pl.read_parquet(path("results/fits_v3b.parquet")).filter(pl.col("model") == "QHN")
    e = pl.read_parquet(path("results/fits_v3bc.parquet")).filter(pl.col("model") == "EXP")
    ex = pl.read_parquet(path("results/fits_v3b.parquet")).filter(pl.col("model") == "EXP")
    j = (q.select(KEYS + ["n_windows", "days_test", pl.col("eb_ll_test_joint").alias("qj"), pl.col("eb_ll_test_effort").alias("qe")])
         .join(e.select(KEYS + [pl.col("eb_ll_test_joint").alias("cj"), pl.col("eb_ll_test_effort").alias("ce")]), on=KEYS)
         .join(ex.select(KEYS + [pl.col("eb_ll_test_joint").alias("xj"), pl.col("eb_ll_test_effort").alias("xe")]), on=KEYS)
         .filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0)))
    days = j["days_test"].to_numpy()
    col = lambda c: j[c].to_numpy()
    out = {"real": {"n_units": j.height,
                    "joint_per_day": {"QHN": float(col("qj").sum() / days.sum()), "EXPc": float(col("cj").sum() / days.sum()),
                                      "EXP": float(col("xj").sum() / days.sum())},
                    "effort_per_day": {"QHN": float(col("qe").sum() / days.sum()), "EXPc": float(col("ce").sum() / days.sum()),
                                       "EXP": float(col("xe").sum() / days.sum())},
                    "QHN_minus_EXPc_joint": paired(col("qj"), col("cj"), days, rng),
                    "QHN_minus_EXPc_effort": paired(col("qe"), col("ce"), days, rng),
                    "QHN_minus_EXP_joint": paired(col("qj"), col("xj"), days, rng)}}
    gap = out["real"]["joint_per_day"]["QHN"] - out["real"]["joint_per_day"]["EXP"]
    out["real"]["share_of_QHN_EXP_gap_closed_by_EXPc"] = float(
        (out["real"]["joint_per_day"]["EXPc"] - out["real"]["joint_per_day"]["EXP"]) / gap) if gap else None
    print(out["real"], flush=True)

    # population-level model recovery in the fitted regime
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == MODULE)
    kappa = float(traj["total_effort"].median())
    T, e_max = cfg_b["t_max"], cfg_b["e_max"]
    bias = weekday_bias(units_for_module(traj)[0], T)
    pb, pc_ = np.load(path("results/priors_v3b.npz")), np.load(path("results/priors_v3bc.npz"))
    bg = pb[f"background_{MODULE}"][np.arange(T) % 7]
    R = reward_saturating(np.arange(e_max + 1), kappa)
    specs = {"QHN": ("QHN", cfg_b, pb[f"{MODULE}_QHN"]), "EXPc": ("EXP", cfg_c, pc_[f"{MODULE}_EXP"])}
    tabs = {name: table_stop(m, kappa, cfg, bias=bias, background=bg)[0::2] for name, (m, cfg, _) in specs.items()}
    rec = {}
    for gen, (m, cfg, pri) in specs.items():
        gr = tabs[gen][1]
        pi = pri.astype(np.float64)
        pi /= pi.sum()
        idx = rng.choice(pi.size, size=N, p=pi)
        lp = log_policy_stop(m, gr["disc"][idx], gr["c"][idx], gr["lam"][idx], R, T, f=gr["f"][idx], delta=gr["delta"][idx],
                             h=gr["h"][idx], lam_s=gr["lam_s"][idx], bias=bias, omega=gr["omega"][idx], background=bg)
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
            tab = tabs[name][0]
            llf, llt = loglik(mats["fit"], tab), loglik(mats["test"], tab)
            pp[name] = posterior_predictive_ll(llf, llt, npmle(llf)[0])
        d = pp["QHN"] - pp["EXPc"]
        boot = np.array([d[rng.integers(0, N, N)].sum() for _ in range(1000)])
        rec[f"{gen}_generated"] = {"QHN_minus_EXPc_total": float(d.sum()), "share_resamples_QHN_wins": float(np.mean(boot > 0))}
        print(gen, rec[f"{gen}_generated"], flush=True)
    out["recovery_DDD"] = rec
    real_ok = out["real"]["QHN_minus_EXPc_joint"]["ci95"][0] > 0
    rec_ok = rec["EXPc_generated"]["share_resamples_QHN_wins"] <= 0.10
    out["decision_A11"] = {"real_ci_excludes_0_for_QHN": bool(real_ok), "EXPc_populations_attributed_to_EXPc_ge_90pct": bool(rec_ok),
                           "present_bias_supported_population_level_v3b": bool(real_ok and rec_ok),
                           "EXPc_closes_half_of_gap": bool((out["real"]["share_of_QHN_EXP_gap_closed_by_EXPc"] or 0) >= 0.5)}
    save_json(out, "results/present_bias_v3b.json")
    print(out["decision_A11"])
