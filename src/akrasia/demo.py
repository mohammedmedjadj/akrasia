"""Logic of the "Which procrastinator are you?" demo (CLAUDE.md §8.1), independent of Streamlit.

One past deadline, one trajectory of daily effort levels (0–3) → posterior over the grid of each
model using the population prior of a reference module (app/priors.npz, from the hierarchical
model), Bayesian model comparison by marginal likelihood, plain-language profile, and simulated
benefit of interim deadlines for that profile. A single trajectory gives a rough estimate, not a
diagnosis.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from akrasia.agents import MODELS, log_policy, reward_saturating
from akrasia.fit import trajectory_states
from akrasia.policy_tables import grid
from akrasia.simulate import even_segments, run_schedule

REFERENCE_MODULE = "DDD"   # κ and prior from this module (median κ among modules)


def load_prior(priors_path: Path, model: str, module: str = REFERENCE_MODULE) -> np.ndarray | None:
    if not Path(priors_path).exists():
        return None
    with np.load(priors_path) as z:
        key = f"{module}_{model}"
        return z[key].astype(np.float64) if key in z else None


def loglik_grid(model: str, levels: list[int], kappa: float, cfg: dict, chunk: int = 400,
                idx: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Log-likelihood of one trajectory for every grid θ of a model (or only the θ in ``idx``;
    the others get −inf)."""
    gr = grid(model, cfg)
    R = reward_saturating(np.arange(cfg["e_max"] + 1), kappa)
    tau, E, a = trajectory_states(levels, cfg["e_max"])
    T = len(levels)
    idx = np.arange(gr["disc"].size) if idx is None else idx
    out = np.full(gr["disc"].size, -np.inf)
    for i in range(0, idx.size, chunk):
        j = idx[i:i + chunk]
        lp = log_policy(model, gr["disc"][j], gr["c"][j], gr["lam"][j], R, T, f=gr["f"][j], delta=gr["delta"][j])
        out[j] = lp[:, tau, E, a].sum(1)
    return out, gr


def analyse(levels: list[int], kappa: float, cfg: dict, priors_path: Path) -> dict:
    """Posterior summaries and model probabilities (equal prior over the four models)."""
    res = {"models": {}}
    log_ev = {}
    for m in MODELS:
        prior = load_prior(priors_path, m)
        n_theta = grid(m, cfg)["disc"].size
        if prior is None or prior.size != n_theta:
            prior = np.full(n_theta, 1.0 / n_theta)
        support = np.flatnonzero(prior > 1e-10 * prior.max())     # population support only (speed)
        ll, gr = loglik_grid(m, levels, kappa, cfg, idx=support)
        lp = ll + np.log(np.maximum(prior, 1e-300))
        log_ev[m] = float(logsumexp(lp))
        post = np.exp(lp - log_ev[m])
        j = int(post.argmax())
        res["models"][m] = {
            "post_mean_disc": float(post @ gr["disc"]), "post_mean_f": float(post @ gr["f"]),
            "post_mean_log_lam": float(post @ np.log(gr["lam"])),
            "post_mean_delta": float(post @ gr["delta"]),
            "map": {"disc": float(gr["disc"][j]), "f": float(gr["f"][j]), "lam": float(gr["lam"][j]),
                    "delta": float(gr["delta"][j])},
            "post_sd_disc": float(np.sqrt(max(post @ gr["disc"] ** 2 - (post @ gr["disc"]) ** 2, 0.0))),
            "max_loglik": float(ll[np.isfinite(ll)].max()),
        }
    lev = np.array([log_ev[m] for m in MODELS])
    prob = np.exp(lev - logsumexp(lev))
    for m, p in zip(MODELS, prob):
        res["models"][m]["model_prob"] = float(p)
    res["best_model"] = MODELS[int(prob.argmax())]
    return res


def profile_text(model: str, summary: dict) -> str:
    d = summary["post_mean_disc"]
    if model in ("QHN", "QHS"):
        bias = "strong" if d < 0.4 else "moderate" if d < 0.75 else "little"
        kind = ("You seem to anticipate your own future procrastination (sophisticated)."
                if model == "QHS" else "You plan as if your future self will follow today's plan (naive).")
        return (f"Present bias: {bias} (β ≈ {d:.2f}; 1 = none), daily discount δ ≈ {summary.get('post_mean_delta', 1.0):.2f}. "
                f"{kind} (Rough estimate: β is hard to identify from one trajectory.)")
    if model == "HYP":
        return f"Hyperbolic discounting with k ≈ {d:.3g} per day: the near future loses value fast, the far future slowly."
    return f"Steady (exponential) discounting with δ ≈ {d:.3f} per day: your plans are time-consistent."


def expected_curve(model: str, theta: dict, levels: list[int], kappa: float, cfg: dict) -> np.ndarray:
    """Model's expected effort on each observed day given the observed state (one-step ahead)."""
    R = reward_saturating(np.arange(cfg["e_max"] + 1), kappa)
    lp = log_policy(model, theta["disc"], cfg["grid"]["c"]["lo"], theta["lam"], R, len(levels), f=theta["f"],
                    delta=theta.get("delta", 1.0))[0]
    tau, E, _ = trajectory_states(levels, cfg["e_max"])
    return (np.exp(lp[tau, E]) * np.arange(4)).sum(-1)


def deadline_benefit(model: str, theta: dict, kappa: float, cfg: dict, n_runs: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    th = {k: np.array([v]) for k, v in theta.items()}
    out = {}
    for s, nd in {"1 deadline": 1, "2 deadlines": 2, "3 deadlines": 3}.items():
        r = run_schedule(model, th, kappa, 35, even_segments(35, nd), n_runs, rng, cfg["grid"]["c"]["lo"])
        out[s] = float(r["completion"][0])
    return out


def optimal_schedule(model: str, disc: float, table_path: Path) -> dict | None:
    """Closest profile (same model, nearest discount parameter) in results/optimal_schedules.csv
    (Experiment 4, simulation). Returns None if the table or the model is missing."""
    if not Path(table_path).exists():
        return None
    with open(table_path, newline="") as fh:
        t = [row for row in csv.DictReader(fh) if row["model"] == model]
    if not t:
        return None
    scale = np.log if model == "HYP" else (lambda v: v)
    i = int(np.argmin(np.abs(scale(np.array([float(row["disc"]) for row in t])) - scale(disc))))
    r = t[i]
    days = str(r["best_schedule_interim_days"] or "").split()
    return {"interim_days": [int(d) for d in days], "n_deadlines": int(r["n_deadlines"]),
            "completion_best": float(r["completion_best"]), "completion_single": float(r["completion_single"]),
            "profile_disc": float(r["disc"]), "quintile": int(r["quintile"])}


def analyse_joint(levels: list[int], submit_days_before: int | None, kappa: float, cfg3: dict, priors_path: Path,
                  module: str = REFERENCE_MODULE, specs: dict | None = None) -> dict | None:
    """Joint model (effort + decision to submit + background study; paper Section 'Modelling the decision to
    submit'): posterior over the β-δ (QHN) and exponential (EXP) joint agents with the fitted population of
    the reference module as prior. ``specs`` = {"EXP": (cfg, priors_path), "QHN": (cfg, priors_path)} when the
    two agents come from different fits (the A17 agents with free cost and submission precision, D-069);
    otherwise both use ``cfg3`` and ``priors_path``. ``submit_days_before``: days before the deadline the work
    was handed in (0 = on the deadline day; None = late or not submitted, censored at the deadline). Returns
    None if the joint-model priors are missing."""
    from akrasia.stopfit import count_matrices, grid_stop
    from akrasia.stopping import log_policy_stop

    specs = specs or {m: (cfg3, priors_path) for m in ("EXP", "QHN")}
    if not all(Path(pp).exists() for _, pp in specs.values()):
        return None
    pri = np.load(specs["QHN"][1])
    H = len(levels)
    T = cfg3["t_max"]
    bg = pri[f"background_{module}"][np.arange(T) % 7]
    R = reward_saturating(np.arange(cfg3["e_max"] + 1), kappa)
    rel = None if submit_days_before is None else -int(submit_days_before)
    Nj, _ = count_matrices(np.array([0]), [list(levels)], [rel], [rel is not None], [H], 1, T, cfg3["e_max"])
    rows, cols = Nj.nonzero()
    counts = np.asarray(Nj[rows, cols]).ravel()
    res, log_ev = {"models": {}}, {}
    for m in ("EXP", "QHN"):
        gr = grid_stop(m, specs[m][0])
        prior = np.load(specs[m][1])[f"{module}_{m}"].astype(np.float64)
        prior /= prior.sum()
        support = np.flatnonzero(prior > 1e-8 * prior.max())
        ll = np.empty(support.size)
        for i in range(0, support.size, 400):                     # small chunks: a free web host has about 1 GB of memory
            k = support[i:i + 400]
            lp = log_policy_stop(m, gr["disc"][k], gr["c"][k], gr["lam"][k], R, T, f=gr["f"][k], delta=gr["delta"][k],
                                 h=gr["h"][k], lam_s=gr["lam_s"][k], omega=gr["omega"][k], background=bg, dtype=np.float64)
            ll[i:i + 400] = (lp.reshape(k.size, -1)[:, cols] * counts[None, :]).sum(1)
        a = ll + np.log(prior[support])
        log_ev[m] = float(logsumexp(a))
        post = np.exp(a - log_ev[m])
        res["models"][m] = {"post_mean_disc": float(post @ gr["disc"][support]),
                            "post_sd_disc": float(np.sqrt(max(post @ gr["disc"][support] ** 2
                                                              - (post @ gr["disc"][support]) ** 2, 0.0))),
                            "post_mean_omega": float(post @ gr["omega"][support]),
                            "post_mean_delta": float(post @ gr["delta"][support]),
                            "post_mean_log10_lam_s": float(post @ np.log10(gr["lam_s"][support]))}
    lev = np.array([log_ev[m] for m in ("EXP", "QHN")])
    prob = np.exp(lev - logsumexp(lev))
    for m, p in zip(("EXP", "QHN"), prob):
        res["models"][m]["model_prob"] = float(p)
    res["p_present_bias"] = float(prob[1])
    return res
