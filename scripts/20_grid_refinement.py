"""Step 20: grid adequacy — local L-BFGS refinement after the grid MLE (CLAUDE.md §6.4, step 4).

For a random sample of units of one module, start from the grid MLE (full data) and maximise the
log-likelihood over continuous transformed parameters (L-BFGS-B, numerical gradients; bounds = grid
range). Reports the log-likelihood gain per day and how far the refined parameters move. A small
gain means the grid is fine enough for the analyses. Output: results/grid_refinement.json.
"""

import numpy as np
import polars as pl
from scipy.optimize import minimize

from akrasia.agents import log_policy, reward_saturating
from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.fit import trajectory_states
from akrasia.weekday import weekday_bias

MODULE, N_UNITS = "DDD", 150

# transformed coordinates per model: (key, forward, inverse)
TR = {
    "logit": (lambda v: np.log(v / (1 - v)), lambda z: 1 / (1 + np.exp(-z))),
    "log": (np.log, np.exp),
    "log1m": (lambda v: np.log(1 - v), lambda z: 1 - np.exp(z)),
}
SPEC = {"EXP": [("disc", "log1m", 1e-4, 0.9), ("f", "log", 1e-4, 3.0), ("lam", "log", 3.0, 3000.0)],
        "QHN": [("disc", "logit", 0.04, 0.9999), ("delta", "log1m", 1e-4, 0.5), ("f", "log", 1e-4, 3.0),
                ("lam", "log", 3.0, 3000.0)]}


def unit_ll(model, theta, seqs, R, T, c, bias, e_max):
    lp = log_policy(model, theta["disc"], c, theta["lam"], R, T, dtype=np.float64, f=theta["f"],
                    delta=theta.get("delta", 1.0), bias=bias)[0]
    tot = 0.0
    for s in seqs:
        tau, E, a = trajectory_states(s, e_max)
        tot += lp[tau, E, a].sum()
    return tot


if __name__ == "__main__":
    cfg = load_config("models")
    T, e_max, c = cfg["t_max"], cfg["e_max"], float(cfg["grid"]["c"]["lo"])
    rng = np.random.default_rng(cfg["seed"])
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == MODULE)
    kappa = float(traj["total_effort"].median())
    t, units = units_for_module(traj)
    bias = weekday_bias(t, T)
    R = reward_saturating(np.arange(e_max + 1), kappa)
    fits = pl.read_parquet(path("results/fits.parquet")).filter(pl.col("code_module") == MODULE)
    pick = rng.choice(units.height, N_UNITS, replace=False)
    out = {"module": MODULE, "n_units": N_UNITS, "models": {}}
    for model, spec in SPEC.items():
        f = fits.filter(pl.col("model") == model).sort("id_student")
        gains, per_day, moves = [], [], []
        for u in pick:
            key = units.row(int(u), named=True)
            row = f.filter((pl.col("code_presentation") == key["code_presentation"]) & (pl.col("id_student") == key["id_student"])).row(0, named=True)
            seqs = t.filter(pl.col("unit") == key["unit"])["effort"].to_list()
            days = sum(len(s) for s in seqs)
            start = {"disc": row["full_disc"], "f": row["full_f"], "lam": row["full_lam"], "delta": row["full_delta"]}
            ll0 = unit_ll(model, start, seqs, R, T, c, bias, e_max)

            def unpack(z):
                th = dict(start)  # noqa: B023 (used within this iteration)
                for zi, (k, tr, lo, hi) in zip(z, spec):  # noqa: B023 (used within this iteration)
                    th[k] = float(TR[tr][1](zi))
                return th
            z0, bounds = [], []
            for k, tr, lo, hi in spec:
                v = np.clip(start[k] if k != "f" else max(start[k], 1e-4), lo, hi if k != "disc" or model != "EXP" else 1 - 1e-4)
                if k == "disc" and model == "EXP":
                    v = min(v, 1 - 1e-4)
                z0.append(TR[tr][0](v))
                b = sorted([TR[tr][0](lo), TR[tr][0](hi if not (model == "EXP" and k == "disc") else 1 - 1e-4)])
                bounds.append(tuple(b))
            r = minimize(lambda z: -unit_ll(model, unpack(z), seqs, R, T, c, bias, e_max), np.array(z0),  # noqa: B023 (used within this iteration)
                         method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
            gains.append(float(-r.fun - ll0))
            per_day.append(float((-r.fun - ll0) / days))
            moves.append({k: (start[k], unpack(r.x)[k]) for k, *_ in spec})
        g = np.array(per_day)
        out["models"][model] = {"median_gain_per_day": float(np.median(g)), "mean_gain_per_day": float(g.mean()),
                                "p90_gain_per_day": float(np.quantile(g, 0.9)), "max_gain_per_day": float(g.max()),
                                "share_gain_gt_0.01_per_day": float(np.mean(g > 0.01))}
        print(model, out["models"][model], flush=True)
    save_json(out, "results/grid_refinement.json")
