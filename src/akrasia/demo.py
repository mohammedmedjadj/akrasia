"""Logic of the "Which procrastinator are you?" demo (CLAUDE.md §8.1), independent of Streamlit.

One past deadline, one trajectory of daily effort levels (0–3) → posterior over the grid of each
model using the population prior of a reference module (app/priors.npz, from the hierarchical
model), Bayesian model comparison by marginal likelihood, plain-language profile, and simulated
benefit of interim deadlines for that profile. A single trajectory gives a rough estimate, not a
diagnosis.
"""
from __future__ import annotations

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


def loglik_grid(model: str, levels: list[int], kappa: float, cfg: dict, chunk: int = 1600,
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
    import polars as pl

    if not Path(table_path).exists():
        return None
    t = pl.read_csv(table_path).filter(pl.col("model") == model)
    if t.height == 0:
        return None
    scale = np.log if model == "HYP" else (lambda v: v)
    i = int(np.argmin(np.abs(scale(t["disc"].to_numpy()) - scale(disc))))
    r = t.row(i, named=True)
    days = str(r["best_schedule_interim_days"] or "").split()
    return {"interim_days": [int(d) for d in days], "n_deadlines": int(r["n_deadlines"]),
            "completion_best": float(r["completion_best"]), "completion_single": float(r["completion_single"]),
            "profile_disc": float(r["disc"]), "quintile": int(r["quintile"])}
