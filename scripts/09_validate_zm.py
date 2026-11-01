"""Step 9: Zhang & Ma (2024) validation (CLAUDE.md §7; prereg HV1–HV3 with amendments A1, A2).

Outputs: results/zm_validation.json (aggregate statistics only; per-student fits stay in
data/raw/zhang_ma/derived/ because the OSF data has no license), figures/fig_zm_validation.{pdf,png}.
"""
import numpy as np
import polars as pl

from akrasia import plots
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.validate_zm import ZM_DIR, fit_zm, reproduce_sample, spearman_boot

MIN_N = 20
N_BOOT = 10_000

if __name__ == "__main__":
    cfg = load_config("models")
    lam_min = cfg["identifiable_region"]["lam_min"]
    rng = np.random.default_rng(cfg["seed"])
    sample, _ = reproduce_sample()
    fits = fit_zm(sample, cfg)
    fits.write_parquet(path(ZM_DIR) / "derived" / "zm_fits.parquet")

    def get(model):
        return fits.filter(pl.col("model") == model)

    def test(model, xname, transform, yname, alternative, region=True):
        d = get(model)
        if region:
            d = d.filter(pl.col("lam") >= lam_min)
        if d.height < MIN_N:
            return {"n": d.height, "status": "not testable (n < 20 inside identifiable region)"}
        x = transform(d[xname].to_numpy())
        r = spearman_boot(x, d[yname].to_numpy(), alternative, N_BOOT, rng)
        r["status"] = "tested"
        return r

    ident = lambda v: v  # noqa: E731
    out = {"n_students": sample.height, "lam_min": lam_min,
           "n_inside_region": {m: int((get(m)["lam"] >= lam_min).sum()) for m in ("EXP", "HYP", "QHN", "QHS")},
           "loglik_total": {m: float(get(m)["ll"].sum()) for m in ("EXP", "HYP", "QHN", "QHS")},
           "median_params": {m: {p: float(get(m)[p].median()) for p in ("disc", "f", "lam")}
                             for m in ("EXP", "HYP", "QHN", "QHS")}}
    out["HV1_QHN_beta_vs_lnk"] = test("QHN", "disc", ident, "lnk_lab", "less")
    out["HV2_HYP_logk_vs_lnk"] = test("HYP", "disc", np.log, "lnk_lab", "greater")
    hv3a = test("QHN", "disc", ident, "mucd", "less")
    hv3b = test("HYP", "disc", np.log, "mucd", "greater")
    ps = [r.get("p_value") for r in (hv3a, hv3b)]
    if all(p is not None for p in ps):  # Holm over (a), (b)
        order = np.argsort(ps)
        adj = [None, None]
        running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (2 - rank) * ps[i]))
            adj[i] = running
        hv3a["p_holm"], hv3b["p_holm"] = adj
    out["HV3a_QHN_beta_vs_MUCD"] = hv3a
    out["HV3b_HYP_logk_vs_MUCD"] = hv3b
    # exploratory: all students regardless of region, and other models
    out["exploratory_all_students"] = {
        "QHN_beta_vs_lnk": test("QHN", "disc", ident, "lnk_lab", "two-sided", region=False),
        "HYP_logk_vs_lnk": test("HYP", "disc", np.log, "lnk_lab", "two-sided", region=False),
        "QHS_beta_vs_lnk": test("QHS", "disc", ident, "lnk_lab", "two-sided", region=False),
        "EXP_log1mdelta_vs_lnk": test("EXP", "disc", lambda v: np.log(np.maximum(1 - v, 1e-6)), "lnk_lab",
                                      "two-sided", region=False),
        "QHN_beta_vs_MUCD": test("QHN", "disc", ident, "mucd", "two-sided", region=False),
        "HYP_logk_vs_MUCD": test("HYP", "disc", np.log, "mucd", "two-sided", region=False),
        "QHN_f_vs_MUCD": test("QHN", "f", ident, "mucd", "two-sided", region=False),
    }
    out["reference_lab_lnk_vs_MUCD"] = spearman_boot(sample["lnk_lab"].to_numpy(), sample["mucd"].to_numpy(),
                                                     "greater", N_BOOT, rng)
    out["reference_paper_pearson_r"] = 0.28
    save_json(out, "results/zm_validation.json")
    plots.fig_zm_validation(fits, lam_min, path("figures"))
    import json
    print(json.dumps(out, indent=1)[:4000])
