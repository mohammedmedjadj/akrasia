"""Step 34: model v3 candidate vs v2 (prereg A9). Population level only.

1. Held-out EFFORT prediction on identical days: v3 effort-only posterior predictive vs v2 fitted on the
   same days (subtrunc variant, A7), per agent; paired bootstrap over students.
2. Choice regime: share of population mass for which a noiseless agent never finds working worth its
   start cost (v3 fitted populations vs v2 main).
3. Submission timing: students simulated from each module's v3 fitted population (κ, weekday bias and
   window lengths of the module) vs the observed timing of on-time submissions; total-variation
   distance over 4 bins (the v2 reference is results/submission_explore.json, DDD).
4. Population medians of the parameters.
Options --config/--tag select the variant (v3: A9; v3b: background activity, A10).
Output: results/<tag>_summary.json, figures/fig11_v3_timing or fig12_<tag>_timing.{pdf,png}.
"""
import argparse
import json

import numpy as np
import polars as pl
import yaml

from akrasia import plots
from akrasia.agents import reward_saturating
from akrasia.compare import units_for_module
from akrasia.config import path
from akrasia.data import save_json
from akrasia.stopfit import grid_stop
from akrasia.stopping import log_policy_stop, simulate_stop
from akrasia.weekday import weekday_bias

KEYS = ["code_module", "code_presentation", "id_student"]
BINS = {"more_than_7_days_early": (8, 99), "4_7_days_early": (4, 7), "1_3_days_early": (1, 3), "on_deadline_day": (0, 0)}
N_SIM = 3000


def shares(d):
    d = np.asarray(d)
    return {k: float(((d >= lo) & (d <= hi)).mean()) for k, (lo, hi) in BINS.items()}


def paired(a, b, days, rng, n_boot=2000):
    d = a - b
    idx = (rng.integers(0, d.size, d.size) for _ in range(n_boot))
    boot = np.array([d[i].sum() / days[i].sum() for i in idx])
    return {"diff_ll_per_day": float(d.sum() / days.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}


def wmedian(x, w):
    o = np.argsort(x)
    return float(x[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.5)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/models_v3.yaml")
    ap.add_argument("--tag", default="v3")
    args = ap.parse_args()
    cfg3 = yaml.safe_load(path(args.config).read_text())
    rng = np.random.default_rng([cfg3["seed"], 34])
    v3 = pl.read_parquet(path(f"results/fits_{args.tag}.parquet")).filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    v2 = pl.read_parquet(path("results/fits_subtrunc.parquet")).filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    out = {"effort_heldout": {}, "regime_never_worth_working": {}, "timing": {}, "medians": {}}
    models = [m for m in ("EXP", "QHN") if m in v3["model"].unique().to_list()]
    for m in models:
        a = v3.filter(pl.col("model") == m).select(KEYS + ["days_test", "eb_ll_test_effort"])
        b = v2.filter(pl.col("model") == m).select(KEYS + [pl.col("days_test").alias("d2"), "eb_ll_test"])
        j = a.join(b, on=KEYS)
        assert (j["days_test"] == j["d2"]).all(), "v2 subtrunc and v3 must score the same days"
        days = j["days_test"].to_numpy()
        out["effort_heldout"][m] = {"n_units": j.height, "v3": float(j["eb_ll_test_effort"].sum() / days.sum()),
                                    "v2_subtrunc": float(j["eb_ll_test"].sum() / days.sum()),
                                    "v3_minus_v2": paired(j["eb_ll_test_effort"].to_numpy(), j["eb_ll_test"].to_numpy(), days, rng)}
    if args.tag != "v3" and path("results/fits_v3.parquet").exists():      # gain over the first v3 fit
        base = pl.read_parquet(path("results/fits_v3.parquet")).filter(pl.col("model") == "EXP").select(
            KEYS + [pl.col("eb_ll_test_effort").alias("v3_eff"), pl.col("eb_ll_test_joint").alias("v3_joint")])
        jj = v3.filter(pl.col("model") == "EXP").join(base, on=KEYS)
        dd = jj["days_test"].to_numpy()
        out["vs_v3_EXP"] = {"effort": paired(jj["eb_ll_test_effort"].to_numpy(), jj["v3_eff"].to_numpy(), dd, rng),
                            "joint": paired(jj["eb_ll_test_joint"].to_numpy(), jj["v3_joint"].to_numpy(), dd, rng)}
    pri = np.load(path(f"results/priors_{args.tag}.npz"))
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    T, e_max, c = cfg3["t_max"], cfg3["e_max"], cfg3["c"]
    sims = {}
    for m in models:
        gr = grid_stop(m, cfg3)
        for mod in sorted(traj["code_module"].unique().to_list()):
            sub = traj.filter(pl.col("code_module") == mod)
            kappa = float(sub["total_effort"].median())
            pi = pri[f"{mod}_{m}"].astype(np.float64)
            pi /= pi.sum()
            e = np.arange(1, 4)
            gain = (1 - np.exp(-e / kappa))[None, :] - gr["c"][:, None] * e[None, :] ** 2 - gr["f"][:, None]
            out["regime_never_worth_working"].setdefault(m, {})[mod] = float(pi[gain.max(1) <= 0].sum())
            out["medians"].setdefault(m, {})[mod] = {k: wmedian(gr[k], pi) for k in ("disc", "delta", "c", "f", "lam", "h", "lam_s", "omega")}
            out.setdefault("share_omega_ge_half", {}).setdefault(m, {})[mod] = float(pi[gr["omega"] >= 0.5].sum())
            ontime = sub.filter(pl.col("submitted") & (pl.col("submission_rel_deadline") <= 0)
                                & (-pl.col("submission_rel_deadline") <= pl.col("H") - 1))
            obs = shares(-ontime["submission_rel_deadline"].to_numpy())
            idx = rng.choice(pi.size, size=N_SIM, p=pi)
            bias = weekday_bias(units_for_module(sub)[0], T)
            R = reward_saturating(np.arange(e_max + 1), kappa)
            bgk = f"background_{mod}"
            bg = pri[bgk][np.arange(T) % 7] if bgk in pri.files else None
            lp = log_policy_stop(m, gr["disc"][idx], gr["c"][idx], gr["lam"][idx], R, T, f=gr["f"][idx], delta=gr["delta"][idx],
                                 h=gr["h"][idx], lam_s=gr["lam_s"][idx], bias=bias, plan=cfg3.get("plan", "max"),
                                 omega=gr["omega"][idx] if bg is not None else None, background=bg)
            H = rng.choice(sub["H"].to_numpy(), size=N_SIM)
            _, sd = simulate_stop(lp, H, rng)
            sim = shares(H - 1 - sd)
            out["timing"].setdefault(m, {})[mod] = {"observed": obs, "simulated": sim,
                                                    "tv": 0.5 * sum(abs(sim[k] - obs[k]) for k in BINS)}
            sims[(m, mod)] = sim
            del lp
    v2reg = json.loads(path("results/exp4_mechanism.json").read_text())["share_never_worth_working"]["EXP"]
    out["regime_v2_EXP"] = v2reg
    out["n_modules_regime_lower_than_v2_EXP"] = sum(out["regime_never_worth_working"]["EXP"][k] < v2reg[k] for k in v2reg)
    out["tv_EXP_median"] = float(np.median([v["tv"] for v in out["timing"]["EXP"].values()]))
    out["tv_EXP_DDD"] = out["timing"]["EXP"]["DDD"]["tv"]
    out["tv_v2_DDD_best"] = json.loads(path("results/submission_explore.json").read_text())["best_run"]["total_variation_vs_observed"]
    if args.tag not in ("v3", "v3b"):
        pass
    elif args.tag == "v3":
        out["prereg_A9"] = {"1_regime_lower_in_5_of_7": out["n_modules_regime_lower_than_v2_EXP"] >= 5,
                            "2_tv_below_0.3": out["tv_EXP_median"] < 0.3}
    else:
        out["prereg_A10"] = {
            "1_effort_gain_ge_40_millinats": out["vs_v3_EXP"]["effort"]["diff_ll_per_day"] >= 0.040,
            "2_tv_le_0.40": out["tv_EXP_median"] <= 0.40,
            "3_omega_ge_half_majority_in_5_of_7": sum(v > 0.5 for v in out["share_omega_ge_half"]["EXP"].values()) >= 5}
    save_json(out, f"results/{args.tag}_summary.json")
    plots.fig11_v3_timing(out, path("figures"), stem="fig11_v3_timing" if args.tag == "v3" else f"fig12_{args.tag}_timing")
    print(json.dumps({k: out[k] for k in ("effort_heldout", "regime_never_worth_working", "n_modules_regime_lower_than_v2_EXP",
                                          "tv_EXP_median", "tv_v2_DDD_best", "vs_v3_EXP", "share_omega_ge_half",
                                          "prereg_A9", "prereg_A10") if k in out}, indent=1))
    print({mod: {k: round(v, 3) for k, v in d.items()} for mod, d in out["medians"]["EXP"].items()})
