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
from akrasia.compare import units_for_module
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.identification import fisher, fisher_stop
from akrasia.weekday import weekday_bias

MODULE = "DDD"
EPS = 1e-3  # finite-difference step (also the default of akrasia.identification.fisher)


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
    # exploratory (model v3 design, docs/model_v3_submission.md): same QHN points when the agent also
    # chooses when to submit (holding cost h = 0.005, submission precision λ_s = 1000 fixed, "max" plans)
    for p_ in [p for p in out["points"] if p["model"] == "QHN"]:
        beta = p_["beta"]
        phi = np.array([np.log(beta / (1 - beta)), np.log(1 - p_["delta"]), np.log(p_["f"]), np.log(p_["lam"]), np.log(0.005)])
        with np.errstate(invalid="ignore"):
            I3, sub_day = fisher_stop("QHN", phi, kappa, H_counts, cfg, bias, lam_s=1000.0)
        se3 = np.sqrt(max(np.linalg.pinv(I3)[0, 0], 0)) * beta * (1 - beta)
        p_["with_submission"] = {"h": 0.005, "lam_s": 1000.0, "expected_submission_day_index": float(sub_day),
                                 "windows_for_se_beta_0.1": float((se3 / 0.1) ** 2)}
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
