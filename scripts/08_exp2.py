"""Step 8: Experiment 2 — which virtual student fits best? (CLAUDE.md §7, prereg H2 + A1/A2).

Inputs: results/fits.parquet (scripts/07_fit.py), data/processed/trajectories.parquet.
Outputs: results/exp2_summary.json, results/exp2_shares_by_module.csv, results/exp2_winners.parquet,
figures/fig2_model_comparison.{pdf,png}.
"""
import numpy as np
import polars as pl

from akrasia import plots
from akrasia.agents import MODELS
from akrasia.compare import bootstrap_shares, multinomial_baseline, winners
from akrasia.config import load_config, path
from akrasia.data import save_json

N_BOOT = 10_000

if __name__ == "__main__":
    cfg = load_config("models")
    lam_min = cfg["identifiable_region"]["lam_min"]
    rng = np.random.default_rng(cfg["seed"])
    fits = pl.read_parquet(path("results/fits.parquet"))
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    keys = ["code_module", "code_presentation", "id_student"]

    n_units = fits.select(keys).unique().height
    insufficient = fits.filter((pl.col("model") == "QHN") & (pl.col("n_windows") < 2)).height
    w = winners(fits)
    W = w.select([f"w_{m}" for m in MODELS]).to_numpy()

    def share_stats(Wm):
        boot = np.concatenate([bootstrap_shares(Wm, 500, rng) for _ in range(N_BOOT // 500)])
        est = Wm.mean(0)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        others = [j for j in range(4) if MODELS[j] != "QHN"]
        q = MODELS.index("QHN")
        diff_max = boot[:, q] - boot[:, others].max(1)
        diffs = {MODELS[j]: np.percentile(boot[:, q] - boot[:, j], [2.5, 97.5]).tolist() for j in others}
        d_lo, d_hi = np.percentile(diff_max, [2.5, 97.5])
        if d_lo > 0:
            verdict = "supported"
        elif any(v[1] < 0 for v in diffs.values()):
            verdict = "contradicted"
        else:
            verdict = "inconclusive"
        return {"n": int(Wm.shape[0]),
                "share": dict(zip(MODELS, est.tolist())),
                "ci95": {m: [float(lo[j]), float(hi[j])] for j, m in enumerate(MODELS)},
                "qhn_minus_best_other_ci95": [float(d_lo), float(d_hi)],
                "qhn_minus_each_ci95": diffs, "H2_verdict": verdict}

    main = share_stats(W)
    # secondary: units whose winning model's fitted λ (fit windows) is in the identifiable region
    lam_w = fits.select(keys + ["model", "fit_lam"]).join(w.select(keys + ["winner"]), on=keys)
    lam_w = lam_w.filter(pl.col("model") == pl.col("winner")).select(keys + ["fit_lam"])
    w2 = w.join(lam_w, on=keys)
    inside = w2.filter(pl.col("fit_lam") >= lam_min)
    secondary = share_stats(inside.select([f"w_{m}" for m in MODELS]).to_numpy())

    # held-out LL per day: agents + multinomial baseline
    base = multinomial_baseline(traj).select(keys + ["ll_test", "days_test"]).rename(
        {"ll_test": "ll_BASE", "days_test": "d_BASE"})
    ll = fits.filter(pl.col("n_windows") >= 2).pivot(on="model", index=keys + ["days_test"], values="ll_test")
    ll = ll.join(base, on=keys)
    pop = {m: float(ll[m].sum() / ll["days_test"].sum()) for m in MODELS}
    pop["BASE"] = float(ll["ll_BASE"].sum() / ll["days_test"].sum())
    per_unit = {m: (ll[m] / ll["days_test"]).to_numpy() for m in MODELS}
    per_unit["BASE"] = (ll["ll_BASE"] / ll["days_test"]).to_numpy()
    medians = {m: float(np.median(v)) for m, v in per_unit.items()}
    beats_base = {m: float(np.mean(per_unit[m] > per_unit["BASE"])) for m in MODELS}
    best_agent = np.max(np.stack([per_unit[m] for m in MODELS]), 0)
    paired = {}
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            d = per_unit[a] - per_unit[b]
            idx = rng.integers(0, d.size, (2000, d.size))
            bm = d[idx].mean(1)
            paired[f"{a}-{b}"] = {"mean_diff_ll_per_day": float(d.mean()),
                                  "ci95": np.percentile(bm, [2.5, 97.5]).tolist(),
                                  "share_a_better": float(np.mean(d > 0))}
    full = fits.with_columns(bic=-2 * pl.col("ll_full") + 3 * np.log(pl.col("days_fit") + pl.col("days_test")))
    bic = {m: float(full.filter(pl.col("model") == m)["bic"].sum()) for m in MODELS}

    by_mod = (w.group_by("code_module").agg([pl.col(f"w_{m}").mean().alias(m) for m in MODELS] + [pl.len().alias("n")])
              .sort("code_module"))
    by_mod.write_csv(path("results/exp2_shares_by_module.csv"))
    w2.write_parquet(path("results/exp2_winners.parquet"))
    region_share = {m: float((fits.filter(pl.col("model") == m)["full_lam"] >= lam_min).mean()) for m in MODELS}
    summary = {
        "n_units_total": n_units, "n_units_insufficient_data_lt2_windows": insufficient,
        "n_units_compared": main["n"], "n_bootstrap": N_BOOT,
        "H2_all_units": main, "H2_secondary_inside_identifiable_region": secondary,
        "heldout_ll_per_day_population": pop, "heldout_ll_per_day_median_unit": medians,
        "share_units_agent_beats_multinomial_baseline": beats_base,
        "share_units_best_agent_beats_baseline": float(np.mean(best_agent > per_unit["BASE"])),
        "paired_comparisons": paired, "bic_total_full_data": bic,
        "share_units_full_fit_inside_region_by_model": region_share,
        "fitted_param_medians_full": {m: {p: float(fits.filter(pl.col("model") == m)[f"full_{p}"].median())
                                          for p in ("disc", "f", "lam")} for m in MODELS},
    }
    save_json(summary, "results/exp2_summary.json")
    plots.fig2_model_comparison(main, secondary, by_mod, path("figures"))
    import json
    print(json.dumps({k: summary[k] for k in ("n_units_compared", "heldout_ll_per_day_population",
                                               "share_units_agent_beats_multinomial_baseline")}, indent=1))
    print("H2", main["share"], main["H2_verdict"], "| inside:", secondary["n"], secondary["share"], secondary["H2_verdict"])
