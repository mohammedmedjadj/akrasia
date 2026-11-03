"""Step 22: parametric hierarchical Bayesian model (NumPyro, CLAUDE.md §10; DECISIONS D-042) as a
robustness check of the non-parametric EB population distributions.

For each module and for EXP and QHN: random subsample of students, grid restricted to points within
10 nats of some student's best fit, NUTS on (μ, Σ) of a multivariate normal population on the
transformed parameter axes. Reports posterior means and 95 % intervals of population summaries
(median δ for EXP; share β < 1, median β and median δ for QHN) next to the EB (NPMLE) values, plus
R-hat-free diagnostics (single chain: ESS, divergences). Each fit is repeated on NP_REPS independent
student subsamples (replicate 0 in "fits", all replicates in "replicates") to measure how much the
estimates depend on the subsample (D-056). Output: results/numpyro_hier.json.
"""
import json
import os
import time

import numpy as np

from akrasia.bayes_hier import design, ess, grid_weights, restrict, run_nuts
from akrasia.config import load_config, path
from akrasia.data import save_json

N_UNITS = int(os.environ.get("NP_N_UNITS", "300"))
MODULES = os.environ.get("NP_MODULES", "AAA,BBB,CCC,DDD,EEE,FFF,GGG").split(",")
REPS = int(os.environ.get("NP_REPS", "3"))
WARM, SAMP = int(os.environ.get("NP_WARMUP", "300")), int(os.environ.get("NP_SAMPLES", "300"))


def wquant(x, w, q):
    o = np.argsort(x)
    return float(x[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), q)])


if __name__ == "__main__":
    cfg = load_config("models")
    priors = np.load(path("app/priors.npz"))
    outp = path("results/numpyro_hier.json")
    out = json.loads(outp.read_text()) if outp.exists() else {"n_units": N_UNITS, "warmup": WARM, "samples": SAMP, "fits": {}}
    reps_out = out.setdefault("replicates", {})
    for mod in MODULES:
        for model in os.environ.get("NP_MODELS", "EXP,QHN").split(","):
            key = f"{mod}_{model}"
            for rep in range(REPS):
                if str(rep) in reps_out.get(key, {}):
                    continue
                t0 = time.time()
                # one independent stream per (module, model, subsample): results do not depend on resume history (D-056)
                rng = np.random.default_rng([cfg["seed"], rep, *key.encode()])
                ll = np.load(path(f"data/cache/ll/ll_full_{mod}_{model}.npy"))
                sub = ll[rng.choice(ll.shape[0], min(N_UNITS, ll.shape[0]), replace=False)].astype(np.float64)
                Z, names, info = design(model, cfg)
                keep = restrict(sub, 10.0)
                samples, div = run_nuts(sub[:, keep], Z[keep], n_warmup=WARM, n_samples=SAMP, seed=int(rng.integers(1e6)))
                W = grid_weights(samples, Z[keep])
                gr = {k: v[keep] for k, v in info["grid"].items() if k != "axes"}
                summ = {}
                if model == "QHN":
                    summ["share_beta_lt_1"] = W[:, gr["disc"] < 0.999].sum(1)
                    summ["median_beta"] = np.array([wquant(gr["disc"], w, 0.5) for w in W])
                    summ["median_delta"] = np.array([wquant(gr["delta"], w, 0.5) for w in W])
                else:
                    summ["median_delta"] = np.array([wquant(gr["disc"], w, 0.5) for w in W])
                summ["median_f"] = np.array([wquant(gr["f"], w, 0.5) for w in W])
                # EB (NPMLE on all students and the full grid) for comparison
                gfull = info["grid"]
                pi = priors[key].astype(np.float64)
                eb = {"median_f": wquant(gfull["f"], pi, 0.5)}
                if model == "QHN":
                    eb.update(share_beta_lt_1=float(pi[gfull["disc"] < 0.999].sum()), median_beta=wquant(gfull["disc"], pi, 0.5),
                              median_delta=wquant(gfull["delta"], pi, 0.5))
                else:
                    eb["median_delta"] = wquant(gfull["disc"], pi, 0.5)
                rec = {
                    "axes": names, "n_grid_kept": int(keep.size), "divergences": div,
                    "ess_mu_min": float(min(ess(samples["mu"][:, j]) for j in range(Z.shape[1]))),
                    "posterior": {k: {"mean": float(v.mean()), "ci95": np.percentile(v, [2.5, 97.5]).tolist()} for k, v in summ.items()},
                    "eb_npmle": eb, "seconds": round(time.time() - t0)}
                reps_out.setdefault(key, {})[str(rep)] = rec
                if rep == 0:
                    out["fits"][key] = rec
                save_json(out, "results/numpyro_hier.json")
                print(key, rep, json.dumps(rec), flush=True)
