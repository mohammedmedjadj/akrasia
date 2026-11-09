"""Step 26: split-half reliability of the fitted parameters (prereg A8 point 2).

For each module and agent (EXP, QHN; main v2 specification with weekday bias), EB posterior means are
computed separately from a student's odd-ranked windows (1st, 3rd, …) and even-ranked windows, using
the module's full-data population distribution (app/priors.npz) as the prior. Split-half reliability
= Pearson r across students with ≥ 4 windows; Spearman–Brown gives the full-length reliability.

Model-implied benchmark: the same students (same number and lengths of windows) are re-simulated
from parameters drawn from the same population distribution, and the same reliability is computed
(plus the correlation of each half's estimate with the truth). If the agent were the true data-
generating process, observed and model-implied reliabilities would agree; a lower observed value
indicates misspecification (e.g. parameters that change between windows).
Output: results/reliability.json, figures/fig9_reliability.{pdf,png}.
"""
import numpy as np
import polars as pl

from akrasia import plots
from akrasia.agents import log_policy, reward_saturating, simulate
from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.fit import count_matrix, loglik
from akrasia.hierarchical import posterior
from akrasia.policy_tables import table
from akrasia.weekday import weekday_bias

MIN_WINDOWS = 4


def features(m, gr):
    f = {"log_f": np.log(gr["f"] + 1e-3), "log_lam": np.log(gr["lam"])}
    if m == "EXP":
        f["log_1m_delta"] = np.log(1 - gr["disc"] + 1e-3)
    else:
        f["beta"] = gr["disc"]
        f["log_1m_delta"] = np.log(1 - gr["delta"] + 1e-3)
    return f


def halves(t, n_units, cfg):
    out = []
    for s in ("fit", "test"):
        sub = t.filter(pl.col("split") == s)
        out.append(count_matrix(sub["unit"].to_numpy(), sub["effort"].to_list(), n_units, cfg["t_max"], cfg["e_max"]))
    return out


def rel(a, b):
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"split_half_r": r, "spearman_brown": 2 * r / (1 + r) if not np.isnan(r) and r > -1 else float("nan")}


if __name__ == "__main__":
    cfg = load_config("models")
    priors = np.load(path("app/priors.npz"))
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    out = {"min_windows": MIN_WINDOWS, "modules": {}}
    for mod in sorted(traj["code_module"].unique().to_list()):
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        t, units = units_for_module(sub)
        bias = weekday_bias(t, cfg["t_max"])
        keep = units.filter(pl.col("n_windows") >= MIN_WINDOWS)["unit"].to_numpy()
        Nf, Nt = halves(t, units.height, cfg)
        # simulated copies of the same students: same number and lengths of windows, same ranks
        tt = t.filter(pl.col("unit").is_in(keep.tolist())).select("unit", "rank", "H", "split")
        rng = np.random.default_rng([cfg["seed"], 26, sum(map(ord, mod))])
        out["modules"][mod] = {"n_units": int(keep.size)}
        for m in ("EXP", "QHN"):
            tab, gr = table(m, kappa, cfg, bias=bias)
            pi = priors[f"{mod}_{m}"].astype(np.float64)
            pi /= pi.sum()
            feats = features(m, gr)
            res = {}
            post = [posterior(loglik(N[keep], tab), pi) for N in (Nf, Nt)]
            res["observed"] = {k: rel(post[0] @ v, post[1] @ v) for k, v in feats.items()}
            # model-implied
            idx = rng.choice(pi.size, size=keep.size, p=pi)
            uniq, inv = np.unique(idx, return_inverse=True)
            R = reward_saturating(np.arange(cfg["e_max"] + 1), kappa)
            lp = log_policy(m, gr["disc"][uniq], gr["c"][uniq], gr["lam"][uniq], R, cfg["t_max"],
                            f=gr["f"][uniq], delta=gr["delta"][uniq], bias=bias)
            pos = {u: i for i, u in enumerate(keep.tolist())}
            ids, seqs, splits = [], [], []
            for rk, g in tt.group_by("rank", maintain_order=True):
                rows = np.array([pos[u] for u in g["unit"].to_list()])
                H = g["H"].to_numpy()
                acts = simulate(lp[inv[rows]], H, rng)
                for j, r_ in enumerate(rows):
                    ids.append(r_)
                    seqs.append(acts[j, : H[j]].tolist())
                    splits.append(g["split"][j])
            ids, splits = np.array(ids), np.array(splits)
            Ns = [count_matrix(ids[splits == s], [q for q, sp in zip(seqs, splits) if sp == s], keep.size,
                               cfg["t_max"], cfg["e_max"]) for s in ("fit", "test")]
            spost = [posterior(loglik(N, tab), pi) for N in Ns]
            res["model_implied"] = {}
            for k, v in feats.items():
                d = rel(spost[0] @ v, spost[1] @ v)
                d["r_half_with_truth"] = float(np.corrcoef(spost[0] @ v, v[idx])[0, 1]) if (spost[0] @ v).std() > 0 else float("nan")
                res["model_implied"][k] = d
            del tab, lp, post, spost
            out["modules"][mod][m] = res
            print(mod, m, {k: (round(res["observed"][k]["split_half_r"], 2), round(res["model_implied"][k]["split_half_r"], 2))
                           for k in feats}, flush=True)
        save_json(out, "results/reliability.json")
    # summary over modules (weighted by number of students)
    summ = {}
    for m in ("EXP", "QHN"):
        for k in features(m, {"f": np.ones(1), "lam": np.ones(1), "disc": np.ones(1) * 0.5, "delta": np.ones(1) * 0.5}):
            w = np.array([out["modules"][mod]["n_units"] for mod in out["modules"]])
            o = np.array([out["modules"][mod][m]["observed"][k]["split_half_r"] for mod in out["modules"]])
            s = np.array([out["modules"][mod][m]["model_implied"][k]["split_half_r"] for mod in out["modules"]])
            summ[f"{m}_{k}"] = {"observed_weighted_mean_r": float(np.nansum(w * o) / w.sum()),
                                "model_implied_weighted_mean_r": float(np.nansum(w * s) / w.sum()),
                                "observed_range": [float(np.nanmin(o)), float(np.nanmax(o))],
                                "max_abs_gap": float(np.nanmax(np.abs(o - s)))}
    out["summary"] = summ
    save_json(out, "results/reliability.json")
    plots.fig9_reliability(out, path("figures"))
    print(summ)
