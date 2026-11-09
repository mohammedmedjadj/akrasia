"""Step 27: identification geometry of the β-δ agent (prereg A8 point 3). Analytic/simulation only.

Expected Fisher information of one student's parameters from one assessment window, computed exactly
(no sampling): the state distribution over cumulative effort E is propagated forward under the
agent's own policy from E = 0 at the window start, and

    I(φ) = Σ_τ Σ_E P(τ, E) Σ_e π(e | τ, E) ∇φ log π(e | τ, E) ∇φ log π(e | τ, E)ᵀ,

averaged over the window lengths H of module DDD (κ and weekday bias of DDD). Gradients by central
finite differences on transformed parameters φ:
  QHN: (logit β, log(1 − δ), log f, log λ);  EXP: (log(1 − δ), log f, log λ).

By the Cramér–Rao bound, with n windows the standard error of φ is at least sqrt(diag(I⁻¹)/n). We
report, for a grid of representative parameter values: the correlations implied by I⁻¹ (which
parameters trade off), the eigenvector of the least-informative direction, and the number of windows
needed for SE(β) ≤ 0.1 — the analytic counterpart of the data-design simulation (script 23).
Output: results/identification.json, figures/fig8_identification.{pdf,png}.
"""
import itertools

import numpy as np
import polars as pl

from akrasia import plots
from akrasia.agents import log_policy, next_index, reward_saturating
from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.weekday import weekday_bias

MODULE = "DDD"
EPS = 1e-3


def to_theta(model, phi):
    if model == "QHN":
        lb, l1d, lf, ll = phi.T
        return {"disc": 1 / (1 + np.exp(-lb)), "delta": 1 - np.exp(l1d), "f": np.exp(lf), "lam": np.exp(ll)}
    l1d, lf, ll = phi.T
    return {"disc": 1 - np.exp(l1d), "delta": np.ones(phi.shape[0]), "f": np.exp(lf), "lam": np.exp(ll)}


def fisher(model, phi0, kappa, H_counts, cfg, bias):
    """Expected Fisher information per window [k, k] at φ0 (average over the H distribution)."""
    k = phi0.size
    T, e_max = cfg["t_max"], cfg["e_max"]
    R = reward_saturating(np.arange(e_max + 1), kappa)
    c = float(cfg["grid"]["c"]["lo"])
    P = np.vstack([phi0] + [phi0 + s * EPS * np.eye(k)[j] for j in range(k) for s in (1, -1)])
    th = to_theta(model, P)
    lp = log_policy(model, th["disc"], c, th["lam"], R, T, dtype=np.float64, f=th["f"], delta=th["delta"],
                    bias=bias)
    logpi = lp[0]                                           # [T, E+1, 4]
    grad = np.stack([(lp[1 + 2 * j] - lp[2 + 2 * j]) / (2 * EPS) for j in range(k)], -1)  # [T, E+1, 4, k]
    pi = np.exp(logpi)
    per_state = np.einsum("tea,teai,teaj->teij", pi, grad, grad)   # [T, E+1, k, k]
    nxt = next_index(e_max)
    I = np.zeros((k, k))
    tot = 0
    for H, cnt in H_counts.items():
        p = np.zeros(e_max + 1)
        p[0] = 1.0
        for tau in range(H - 1, -1, -1):
            I += cnt * np.einsum("e,eij->ij", p, per_state[tau])
            q = np.zeros(e_max + 1)
            np.add.at(q, nxt.ravel(), (p[:, None] * pi[tau]).ravel())
            p = q
        tot += cnt
    return I / tot


if __name__ == "__main__":
    cfg = load_config("models")
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == MODULE)
    kappa = float(traj["total_effort"].median())
    bias = weekday_bias(units_for_module(traj)[0], cfg["t_max"])
    Hc = traj.group_by("H").len().sort("H")
    H_counts = dict(zip(Hc["H"].to_list(), Hc["len"].to_list()))
    out = {"module": MODULE, "kappa": kappa, "eps": EPS, "points": []}
    grid_q = list(itertools.product([0.5, 0.8, 0.95], [0.9, 0.99], [0.03, 0.27], [10.0, 100.0]))
    for beta, delta, f, lam in grid_q:
        phi = np.array([np.log(beta / (1 - beta)), np.log(1 - delta), np.log(f), np.log(lam)])
        I = fisher("QHN", phi, kappa, H_counts, cfg, bias)
        cov = np.linalg.pinv(I)
        sd = np.sqrt(np.maximum(np.diag(cov), 0))
        corr = cov / np.outer(sd, sd)
        w, V = np.linalg.eigh(I)
        se_beta_1 = sd[0] * beta * (1 - beta)                 # delta method: dβ/dlogitβ = β(1 − β)
        out["points"].append({
            "model": "QHN", "beta": beta, "delta": delta, "f": f, "lam": lam,
            "fisher_per_window": I.tolist(), "cond_number": float(w.max() / max(w.min(), 1e-300)),
            "weakest_direction": V[:, 0].tolist(), "corr_inverse": corr.tolist(),
            "se_beta_one_window": float(se_beta_1),
            "windows_for_se_beta_0.1": float((se_beta_1 / 0.1) ** 2),
            "corr_beta_delta": float(corr[0, 1]), "corr_beta_f": float(corr[0, 2]), "corr_beta_lam": float(corr[0, 3]),
        })
        print(f"β={beta} δ={delta} f={f} λ={lam}: n(SE β ≤ .1) = {out['points'][-1]['windows_for_se_beta_0.1']:.0f}, "
              f"r(β,δ) = {corr[0, 1]:+.2f}, r(β,f) = {corr[0, 2]:+.2f}, r(β,λ) = {corr[0, 3]:+.2f}", flush=True)
    for delta, f, lam in itertools.product([0.9, 0.99], [0.03, 0.27], [10.0, 100.0]):
        phi = np.array([np.log(1 - delta), np.log(f), np.log(lam)])
        I = fisher("EXP", phi, kappa, H_counts, cfg, bias)
        cov = np.linalg.pinv(I)
        sd = np.sqrt(np.maximum(np.diag(cov), 0))
        se_delta_1 = sd[0] * (1 - delta)
        out["points"].append({"model": "EXP", "delta": delta, "f": f, "lam": lam, "fisher_per_window": I.tolist(),
                              "se_delta_one_window": float(se_delta_1),
                              "windows_for_se_delta_0.01": float((se_delta_1 / 0.01) ** 2),
                              "corr_inverse": (cov / np.outer(sd, sd)).tolist()})
    q = [p for p in out["points"] if p["model"] == "QHN"]
    n = np.array([p["windows_for_se_beta_0.1"] for p in q])
    out["summary"] = {
        "qhn_windows_for_se_beta_0.1": {"min": float(n.min()), "median": float(np.median(n)), "max": float(n.max())},
        "qhn_share_points_needing_more_than_6_windows": float((n > 6).mean()),
        "qhn_share_points_needing_more_than_48_windows": float((n > 48).mean()),
        "qhn_median_abs_corr_beta_delta": float(np.median([abs(p["corr_beta_delta"]) for p in q])),
        "qhn_median_abs_corr_beta_f": float(np.median([abs(p["corr_beta_f"]) for p in q])),
        "qhn_median_abs_corr_beta_lam": float(np.median([abs(p["corr_beta_lam"]) for p in q])),
        "qhn_share_points_max_abs_corr_beta_gt_0.7": float(np.mean(
            [max(abs(p["corr_beta_delta"]), abs(p["corr_beta_f"]), abs(p["corr_beta_lam"])) > 0.7 for p in q])),
    }
    save_json(out, "results/identification.json")
    plots.fig8_identification(out, path("figures"))
    print(out["summary"])
