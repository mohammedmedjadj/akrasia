"""Step 32: parameter recovery of the submission-choice agents (model v3 candidate) — BEFORE any
real-data fit (CLAUDE.md rule 6; docs/model_v3_submission.md).

1,000 agents per model drawn uniformly from the grid interior (transformed scale), 6 windows each in
the DDD environment (κ, weekday bias, window lengths), simulated with akrasia.stopping (effort until
submission). Refitted on the same grid by empirical Bayes (NPMLE + posterior means). Reported: Pearson
r between true and EB posterior mean per parameter (sampling scale), and the same agents' recovery when
only the effort choices are used (submission decisions ignored), to measure what observing submission
adds. Output: results/recovery_v3.json.
"""
import argparse
import json
import os

import numpy as np
import polars as pl
import yaml

from akrasia.agents import reward_saturating
from akrasia.compare import units_for_module
from akrasia.config import path
from akrasia.data import save_json
from akrasia.fit import loglik
from akrasia.hierarchical import npmle, posterior
from akrasia.policy_tables import axis_values
from akrasia.stopfit import background_levels, count_matrices, table_stop
from akrasia.stopping import log_policy_stop, simulate_stop
from akrasia.weekday import weekday_bias

MODELS = os.environ.get("RV3_MODELS", "EXP,QHN").split(",")


def tr(v, kind):
    v = np.asarray(v, float)
    if kind == "geom":
        return np.log(np.maximum(v, 1e-5))
    if kind == "one_minus_geom":
        return np.log(np.maximum(1 - v, 1e-6))
    return v


def sample(spec, n, rng):
    ax = axis_values(spec)
    if spec["kind"] == "one_minus_geom":
        ax = ax[ax < 1]
    elif spec["kind"] == "geom":
        ax = ax[ax > 0]
    lo, hi = (ax[1], ax[-2]) if ax.size >= 4 else (ax[0], ax[-1])   # interior when the axis is long enough
    if spec["kind"] == "one_minus_geom":
        return 1 - np.exp(rng.uniform(np.log(1 - hi), np.log(1 - lo), n))
    if spec["kind"] == "geom":
        return np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    return rng.uniform(lo, hi, n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/models_v3.yaml")
    ap.add_argument("--tag", default="v3")
    args = ap.parse_args()
    cfg3 = yaml.safe_load(path(args.config).read_text())
    rc = cfg3["recovery"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == rc["module"])
    kappa = float(traj["total_effort"].median())
    tu = units_for_module(traj)[0]
    bias = weekday_bias(tu, cfg3["t_max"])
    bg = background_levels(tu.filter(pl.col("split") == "fit"), cfg3["t_max"]) if cfg3.get("background") else None
    H_pool = traj["H"].to_numpy()
    T, e_max = cfg3["t_max"], cfg3["e_max"]
    R = reward_saturating(np.arange(e_max + 1), kappa)
    outp = path(f"results/recovery_{args.tag}.json")
    out = json.loads(outp.read_text()) if outp.exists() else {"module": rc["module"], "models": {}}
    for m in MODELS:
        if m in out["models"]:
            continue
        rng = np.random.default_rng([cfg3["seed"], 32, sum(map(ord, m))])
        spec = cfg3["grid"][m]
        n, nw = rc["n_agents"], rc["n_windows"]
        keys = ("disc", "delta", "f", "lam", "h", "lam_s", "omega")
        th = {k: sample(spec[k], n, rng) if k in spec else np.full(n, 0.0 if k == "omega" else 1.0) for k in keys}
        lp = log_policy_stop(m, th["disc"], cfg3["c"], th["lam"], R, T, f=th["f"], delta=th["delta"], h=th["h"],
                             lam_s=th["lam_s"], bias=bias, plan=cfg3.get("plan", "max"),
                             omega=th["omega"] if bg is not None else None, background=bg)
        ids, seqs, rels, subs, Hs = [], [], [], [], []
        sub_days_early = []
        for _ in range(nw):
            H = rng.choice(H_pool, size=n)
            acts, sd = simulate_stop(lp, H, rng)
            for i in range(n):
                ids.append(i)
                seqs.append(acts[i, : sd[i] + 1].tolist() + [0] * (H[i] - 1 - sd[i]))
                rels.append(int(sd[i] - (H[i] - 1)))
                subs.append(True)
                Hs.append(int(H[i]))
                sub_days_early.append(H[i] - 1 - sd[i])
        del lp
        joint, marg, gr = table_stop(m, kappa, cfg3, bias=bias, background=bg)
        Nj, Nm = count_matrices(np.array(ids), seqs, rels, subs, Hs, n, T, e_max)
        res = {"n_agents": n, "n_windows": nw,
               "simulated_days_early_share": {"0": float(np.mean(np.array(sub_days_early) == 0)),
                                              "1_3": float(np.mean((np.array(sub_days_early) >= 1) & (np.array(sub_days_early) <= 3))),
                                              "gt7": float(np.mean(np.array(sub_days_early) > 7))}}
        for label, N, tab in (("joint", Nj, joint), ("effort_only", Nm, marg)):
            ll = loglik(N, tab)
            post = posterior(ll, npmle(ll)[0])
            res[label] = {}
            for k in keys:
                if k not in spec or axis_values(spec[k]).size < 2:
                    continue
                kind = spec[k]["kind"]
                eb = post @ tr(gr[k], kind)
                res[label][k] = float(np.corrcoef(tr(th[k], kind), eb)[0, 1])
            del ll, post
        del joint, marg
        out["models"][m] = res
        save_json(out, f"results/recovery_{args.tag}.json")
        print(m, json.dumps({k: res[k] for k in ("joint", "effort_only", "simulated_days_early_share")}), flush=True)
