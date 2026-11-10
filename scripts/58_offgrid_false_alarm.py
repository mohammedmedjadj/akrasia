"""Step 58: can grid range or resolution fake the present-bias advantage? (prereg A18.1)

For today's choice the β-δ agent is an exponential agent with costs c/β, f/β and precision λβ, so the QHNcs
grid reaches values the EXPcs grid does not contain. Here the truth is exponential but OFF the grid: in every
module, 1,000 students are drawn from the fitted EXPcs population and every continuous parameter is jittered
log-uniformly within ± half a grid step (c, f > 0, λ, λ_s, 1 − δ; ω ± 0.125 clipped to [0, 0.95]); 6 windows
with the module's κ, weekday bias, background and window lengths. EXPcs and QHNcs are fitted on odd windows
(EB) and compared on even windows, as on real data. Reported per module: QHNcs − EXPcs held-out joint
log-likelihood per day (to compare with the real advantage), share of 1,000 bootstrap resamples won by QHNcs.
Resumable per module. Output: results/offgrid_false_alarm.json.
"""
import json

import numpy as np
import polars as pl
import yaml

from akrasia.agents import reward_saturating
from akrasia.compare import units_for_module
from akrasia.config import path
from akrasia.data import save_json
from akrasia.fit import loglik, n_days
from akrasia.hierarchical import npmle, posterior_predictive_ll
from akrasia.stopfit import count_matrices, grid_stop, table_stop
from akrasia.stopping import log_policy_stop, simulate_stop
from akrasia.weekday import weekday_bias

N, NW = 1000, 6
HALF_STEP = {"c": 0.55, "f": 0.8, "lam": 0.69, "lam_s": 0.6, "one_minus_delta": 0.43}   # half log-steps of the EXPcs grid


def jitter(gr, idx, rng):
    u = lambda h: np.exp(rng.uniform(-h, h, idx.size))
    d = gr["disc"][idx]
    return {"disc": np.where(d < 1, 1 - np.clip((1 - d) * u(HALF_STEP["one_minus_delta"]), 1e-4, 0.9), 1.0),
            "c": gr["c"][idx] * u(HALF_STEP["c"]), "f": gr["f"][idx] * u(HALF_STEP["f"]),
            "lam": gr["lam"][idx] * u(HALF_STEP["lam"]), "lam_s": gr["lam_s"][idx] * u(HALF_STEP["lam_s"]),
            "omega": np.clip(gr["omega"][idx] + rng.uniform(-0.125, 0.125, idx.size), 0.0, 0.95),
            "delta": gr["delta"][idx], "h": gr["h"][idx]}


if __name__ == "__main__":
    cfg_q = yaml.safe_load(path("configs/models_v3bcs_qhn.yaml").read_text())
    cfg_e = yaml.safe_load(path("configs/models_v3bcs.yaml").read_text())
    pe = np.load(path("results/priors_v3bcs.npz"))
    real = json.loads(path("results/submission_precision.json").read_text())["modules"]
    traj_all = pl.read_parquet(path("data/processed/trajectories.parquet"))
    outp = path("results/offgrid_false_alarm.json")
    out = json.loads(outp.read_text()) if outp.exists() else {"n_students": N, "n_windows": NW, "half_log_steps": HALF_STEP,
                                                              "modules": {}}
    T, e_max = cfg_e["t_max"], cfg_e["e_max"]
    gr_e = grid_stop("EXP", cfg_e)
    for mod in sorted(traj_all["code_module"].unique().to_list()):
        if mod in out["modules"]:
            continue
        rng = np.random.default_rng([cfg_e["seed"], 58, sum(map(ord, mod))])
        traj = traj_all.filter(pl.col("code_module") == mod)
        kappa = float(traj["total_effort"].median())
        bias = weekday_bias(units_for_module(traj)[0], T)
        bg = pe[f"background_{mod}"][np.arange(T) % 7]
        R = reward_saturating(np.arange(e_max + 1), kappa)
        pi = pe[f"{mod}_EXP"].astype(np.float64)
        pi /= pi.sum()
        th = jitter(gr_e, rng.choice(pi.size, size=N, p=pi), rng)
        lp = log_policy_stop("EXP", th["disc"], th["c"], th["lam"], R, T, f=th["f"], delta=th["delta"], h=th["h"],
                             lam_s=th["lam_s"], bias=bias, omega=th["omega"], background=bg)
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
                                     [True] * int(sel.sum()), [x for x, k in zip(Hs, sel) if k], N, T, e_max)
        days = n_days(mats["test"][1])
        pp = {}
        for name, (m, cfg) in {"QHN": ("QHN", cfg_q), "EXP": ("EXP", cfg_e)}.items():   # one table in memory at a time
            joint = table_stop(m, kappa, cfg, bias=bias, background=bg)[0]
            llf, llt = loglik(mats["fit"][0], joint), loglik(mats["test"][0], joint)
            del joint
            pp[name] = posterior_predictive_ll(llf, llt, npmle(llf)[0])
            del llf, llt
        d = pp["QHN"] - pp["EXP"]
        boot_idx = [rng.integers(0, N, N) for _ in range(1000)]
        boot = np.array([d[i].sum() / days[i].sum() for i in boot_idx])
        res = {"QHNcs_minus_EXPcs_per_day": float(d.sum() / days.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
               "share_resamples_QHN_wins": float(np.mean(boot > 0)),
               "real_QHNcs_minus_EXPcs_per_day": real[mod]["joint"]["diff_ll_per_day"]}
        res["false_advantage_below_half_of_real"] = bool(res["QHNcs_minus_EXPcs_per_day"] < 0.5 * res["real_QHNcs_minus_EXPcs_per_day"])
        out["modules"][mod] = res
        save_json(out, "results/offgrid_false_alarm.json")
        print(mod, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    mods = out["modules"]
    out["n_modules_below_half"] = sum(v["false_advantage_below_half_of_real"] for v in mods.values())
    out["max_false_advantage_per_day"] = max(v["QHNcs_minus_EXPcs_per_day"] for v in mods.values())
    out["max_share_resamples_QHN_wins"] = max(v["share_resamples_QHN_wins"] for v in mods.values())
    out["prereg_A18_1"] = {"below_half_in_5_of_7": out["n_modules_below_half"] >= 5}
    save_json(out, "results/offgrid_false_alarm.json")
    print({k: v for k, v in out.items() if k != "modules"})
