"""Step 9: Zhang & Ma (2024) validation (CLAUDE.md §7; prereg HV1–HV3 with amendments A1–A5).

Model v2: recovery in the Zhang & Ma environment first (A5 point 3), then HV tests on per-student
empirical-Bayes posterior means (A4). If the EB recovery of the parameter used by a test is
r < 0.7, the test is reported as uninterpretable. MLE-based and region-restricted versions are
secondary. Outputs: results/zm_recovery.json, results/zm_validation.json (aggregate statistics
only; per-student fits stay in data/raw/zhang_ma/derived/ — OSF data has no license),
figures/fig_zm_validation.{pdf,png}.
"""
import json

import numpy as np
import polars as pl

from akrasia import plots
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.validate_zm import (
    ZM_DIR,
    fit_zm,
    reproduce_sample,
    spearman_boot,
    zm_recovery,
)

N_BOOT = 10_000
TARGET_R = 0.7

if __name__ == "__main__":
    cfg = load_config("models")
    lam_min = cfg["identifiable_region"]["lam_min"]
    rng = np.random.default_rng(cfg["seed"])
    rec_path = path("results/zm_recovery.json")
    if rec_path.exists() and json.loads(rec_path.read_text()).get("model_version") == cfg.get("version"):
        rec = json.loads(rec_path.read_text())
    else:
        rec = {"model_version": cfg.get("version"), "n_agents": 84, "n_reps": 5,
               "models": zm_recovery(cfg, n_agents=84, n_reps=5, seed=cfg["seed"])}
        save_json(rec, "results/zm_recovery.json")
    print({m: round(v["pearson_r_disc_eb_mean"], 2) for m, v in rec["models"].items()}, flush=True)

    sample, _ = reproduce_sample()
    fits = fit_zm(sample, cfg)
    fits.write_parquet(path(ZM_DIR) / "derived" / "zm_fits.parquet")

    def test(model, col, yname, alternative, region=False):
        d = fits.filter(pl.col("model") == model)
        if region:
            d = d.filter(pl.col("lam") >= lam_min)
        if d.height < 20:
            return {"n": d.height, "status": "not testable (n < 20)"}
        r = spearman_boot(d[col].to_numpy(), d[yname].to_numpy(), alternative, N_BOOT, rng)
        recov = rec["models"][model]["pearson_r_disc_eb_mean"]
        r["recovery_r_eb"] = recov
        r["status"] = "tested" if recov >= TARGET_R else "uninterpretable (EB recovery r < 0.7 in this environment)"
        return r

    out = {"model_version": cfg.get("version"), "n_students": sample.height,
           "loglik_total": {m: float(fits.filter(pl.col("model") == m)["ll"].sum()) for m in ("EXP", "HYP", "QHN", "QHS")},
           "median_eb_params": {m: {p: float(fits.filter(pl.col("model") == m)[p].median())
                                    for p in ("eb_disc", "eb_f", "eb_delta", "eb_log_lam")}
                                for m in ("EXP", "HYP", "QHN", "QHS")},
           "recovery": {m: v["pearson_r_disc_eb_mean"] for m, v in rec["models"].items()}}
    out["HV1_QHN_beta_vs_lnk"] = test("QHN", "eb_disc", "lnk_lab", "less")
    out["HV2_HYP_logk_vs_lnk"] = test("HYP", "eb_disc_tr", "lnk_lab", "greater")
    hv3a = test("QHN", "eb_disc", "mucd", "less")
    hv3b = test("HYP", "eb_disc_tr", "mucd", "greater")
    ps = [r.get("p_value") for r in (hv3a, hv3b)]
    if all(p is not None for p in ps):  # Holm over (a), (b)
        order = np.argsort(ps)
        adj, running = [None, None], 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (2 - rank) * ps[i]))
            adj[i] = running
        hv3a["p_holm"], hv3b["p_holm"] = adj
    out["HV3a_QHN_beta_vs_MUCD"] = hv3a
    out["HV3b_HYP_logk_vs_MUCD"] = hv3b
    tr = lambda c: c
    out["secondary_mle"] = {
        "QHN_beta_vs_lnk": test("QHN", "disc", "lnk_lab", "less"),
        "HYP_logk_vs_lnk_region": None,
    }
    fits = fits.with_columns(log_disc=pl.col("disc").log())
    out["secondary_mle"]["HYP_logk_vs_lnk_region"] = test("HYP", "log_disc", "lnk_lab", "greater", region=True)
    out["exploratory"] = {
        "QHN_eb_delta_vs_lnk": test("QHN", "eb_delta", "lnk_lab", "two-sided"),
        "QHN_eb_f_vs_MUCD": test("QHN", "eb_f", "mucd", "two-sided"),
        "EXP_eb_disc_vs_lnk": test("EXP", "eb_disc", "lnk_lab", "two-sided"),
    }
    out["reference_lab_lnk_vs_MUCD"] = spearman_boot(sample["lnk_lab"].to_numpy(), sample["mucd"].to_numpy(),
                                                     "greater", N_BOOT, rng)
    out["reference_paper_pearson_r"] = 0.28
    save_json(out, "results/zm_validation.json")
    plots.fig_zm_validation(fits.with_columns(disc=pl.col("eb_disc")), -np.inf, path("figures"))
    print(json.dumps({k: out[k] for k in ("recovery", "HV1_QHN_beta_vs_lnk", "HV2_HYP_logk_vs_lnk",
                                           "HV3a_QHN_beta_vs_MUCD", "HV3b_HYP_logk_vs_MUCD")}, indent=1)[:3500])
