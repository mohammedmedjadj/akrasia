"""Step 60: naive or sophisticated present bias? (prereg A20)

Agents (same choice rule, grids and free parameters; background, c and λ_s free, h = 0):
  QHNsoft — naive, noise-aware plan       (results/fits_v3bcsqn.parquet, configs/models_v3bcs_qhnsoft.yaml)
  QHS     — sophisticated                 (results/fits_v3bcsqs.parquet, configs/models_v3bcs_qhs.yaml)
  EXPsoft — exponential, noise-aware plan (results/fits_v3bcse.parquet,  configs/models_v3bcs_expsoft.yaml)
A20.1 discriminability: per module, 1,000 students × 6 windows simulated from the fitted QHNsoft and QHS
populations, both refitted (EB on odd windows), held-out joint log-likelihood on even windows; share of 1,000
bootstrap resamples won by the generating agent (informative module: ≥ 90 % for both truths). Resumable per module.
A20.2: QHS − QHNsoft on real data, pooled and per module. A20.3: best present-biased agent − EXPsoft; QHNsoft − QHNcs.
Output: results/sophistication.json.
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
KEYS = ["code_module", "code_presentation", "id_student"]
AGENTS = {"QHNsoft": ("v3bcsqn", "QHN", "configs/models_v3bcs_qhnsoft.yaml"),
          "QHS": ("v3bcsqs", "QHN", "configs/models_v3bcs_qhs.yaml")}


def paired(a, b, days, rng, n_boot=2000):
    d = a - b
    idx = (rng.integers(0, d.size, d.size) for _ in range(n_boot))
    boot = np.array([d[i].sum() / days[i].sum() for i in idx])
    return {"diff_ll_per_day": float(d.sum() / days.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "share_students_first_better": float(np.mean(d > 0)), "n_units": int(d.size)}


def load(tag, model):
    f = pl.read_parquet(path(f"results/fits_{tag}.parquet")).filter(
        (pl.col("model") == model) & (pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    return f.select(KEYS + ["days_test", pl.col("eb_ll_test_joint").alias(f"j_{tag}"),
                            pl.col("eb_ll_test_effort").alias(f"e_{tag}"), pl.col("eb_disc").alias(f"disc_{tag}")])


def discriminability(out):
    cfgs = {a: yaml.safe_load(path(c).read_text()) for a, (_, _, c) in AGENTS.items()}
    pris = {a: np.load(path(f"results/priors_{t}.npz")) for a, (t, _, _) in AGENTS.items()}
    traj_all = pl.read_parquet(path("data/processed/trajectories.parquet"))
    ref = cfgs["QHS"]
    T, e_max = ref["t_max"], ref["e_max"]
    for mod in sorted(traj_all["code_module"].unique().to_list()):
        if mod in out["discriminability"]:
            continue
        rng = np.random.default_rng([ref["seed"], 60, sum(map(ord, mod))])
        traj = traj_all.filter(pl.col("code_module") == mod)
        kappa = float(traj["total_effort"].median())
        bias = weekday_bias(units_for_module(traj)[0], T)
        bg = pris["QHS"][f"background_{mod}"][np.arange(T) % 7]
        R = reward_saturating(np.arange(e_max + 1), kappa)
        tabs = {a: table_stop("QHN", kappa, cfgs[a], bias=bias, background=bg)[0::2] for a in AGENTS}
        res = {}
        for gen in AGENTS:
            gr = tabs[gen][1]
            pi = pris[gen][f"{mod}_QHN"].astype(np.float64)
            pi /= pi.sum()
            idx = rng.choice(pi.size, size=N, p=pi)
            lp = log_policy_stop("QHN", gr["disc"][idx], gr["c"][idx], gr["lam"][idx], R, T, f=gr["f"][idx],
                                 delta=gr["delta"][idx], h=gr["h"][idx], lam_s=gr["lam_s"][idx], bias=bias,
                                 plan=cfgs[gen]["plan"], omega=gr["omega"][idx], background=bg)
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
            for a in AGENTS:
                llf, llt = loglik(mats["fit"], tabs[a][0]), loglik(mats["test"], tabs[a][0])
                pp[a] = posterior_predictive_ll(llf, llt, npmle(llf)[0])
                del llf, llt
            d = pp[gen] - pp[next(a for a in AGENTS if a != gen)]
            boot = np.array([d[rng.integers(0, N, N)].sum() for _ in range(1000)])
            res[f"{gen}_generated"] = {"generating_minus_other_total": float(d.sum()),
                                       "share_resamples_generating_wins": float(np.mean(boot > 0))}
        del tabs
        res["informative"] = all(v["share_resamples_generating_wins"] >= 0.9 for v in res.values())
        out["discriminability"][mod] = res
        save_json(out, "results/sophistication.json")
        print(mod, res, flush=True)


if __name__ == "__main__":
    outp = path("results/sophistication.json")
    out = json.loads(outp.read_text()) if outp.exists() else {"n_students": N, "n_windows": NW, "discriminability": {}}
    discriminability(out)
    info = [m for m, v in out["discriminability"].items() if v["informative"]]
    out["informative_modules"] = info
    rng = np.random.default_rng([20261114, 60])
    s, n, e, q = load("v3bcsqs", "QHN"), load("v3bcsqn", "QHN"), load("v3bcse", "EXP"), load("v3bcsq", "QHN")
    j = s.join(n.drop("days_test"), on=KEYS).join(e.drop("days_test"), on=KEYS).join(q.drop("days_test"), on=KEYS)
    days = j["days_test"].to_numpy()
    col = lambda c: j[c].to_numpy()
    out["n_units"] = j.height
    out["joint_per_day"] = {a: float(col(f"j_{t}").sum() / days.sum())
                            for a, t in (("QHS", "v3bcsqs"), ("QHNsoft", "v3bcsqn"), ("EXPsoft", "v3bcse"), ("QHNcs", "v3bcsq"))}
    pairs = {"QHS_minus_QHNsoft": ("v3bcsqs", "v3bcsqn"), "QHS_minus_EXPsoft": ("v3bcsqs", "v3bcse"),
             "QHNsoft_minus_EXPsoft": ("v3bcsqn", "v3bcse"), "QHNsoft_minus_QHNcs": ("v3bcsqn", "v3bcsq"),
             "QHS_minus_QHNcs": ("v3bcsqs", "v3bcsq")}
    for name, (x, y) in pairs.items():
        out[name] = {part: paired(col(f"{p}_{x}"), col(f"{p}_{y}"), days, rng) for part, p in (("joint", "j"), ("effort", "e"))}
    out["modules"] = {}
    for mod in sorted(j["code_module"].unique().to_list()):
        m = (j["code_module"] == mod).to_numpy()
        out["modules"][mod] = {name: paired(col(f"j_{x}")[m], col(f"j_{y}")[m], days[m], rng)
                               for name, (x, y) in pairs.items() if name != "QHS_minus_QHNcs"}
    out["population_mean_beta"] = {"QHS": float(np.average(col("disc_v3bcsqs"))), "QHNsoft": float(np.average(col("disc_v3bcsqn")))}
    d = out["QHS_minus_QHNsoft"]["joint"]
    label = "sophisticated" if d["ci95"][0] > 0 else "naive" if d["ci95"][1] < 0 else "undetermined"
    best = "QHS" if d["diff_ll_per_day"] > 0 else "QHNsoft"
    b = out[f"{best}_minus_EXPsoft"]["joint"]
    npos = sum(v[f"{best}_minus_EXPsoft"]["diff_ll_per_day"] > 0 for v in out["modules"].values())
    lab = lambda v: "sophisticated" if v["ci95"][0] > 0 else "naive" if v["ci95"][1] < 0 else "undetermined"
    out["prereg_A20"] = {"A20_1_n_informative_modules": len(info), "A20_1_pooled_interpretable": len(info) >= 5,
                         "A20_2_pooled_label": label,
                         "A20_2_module_labels_informative_only": {m: lab(out["modules"][m]["QHS_minus_QHNsoft"]) for m in info},
                         "A20_3_best_present_biased": best, "A20_3_n_modules_positive": npos,
                         "A20_3_beats_EXPsoft": bool(b["ci95"][0] > 0 and npos >= 5)}
    save_json(out, "results/sophistication.json")
    print({k: v for k, v in out.items() if k not in ("modules", "discriminability")})
