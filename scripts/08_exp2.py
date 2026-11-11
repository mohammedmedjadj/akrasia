"""Step 8: Experiment 2 (model v2) — which agent describes the population best? (prereg A4–A5)

Primary (A5): population-level empirical-Bayes held-out log-likelihood per day, per model, overall
and per module, with paired bootstrap CIs over students for H5 (QHN vs EXP), H6 (weekday bias) and
H7 (free δ). Per-student winner shares (H2-v2) are reported but declared not testable (per-student
model recovery at chance). Population distributions of the β-δ parameters per module from the EB
population weights.

Inputs: results/fits.parquet, results/fits_nobias.parquet, results/fits_delta1.parquet,
app/priors.npz. Outputs: results/exp2_summary.json, results/exp2_by_module.csv,
results/exp2_population_params.csv, figures/fig2_model_comparison.{pdf,png}.
"""
import numpy as np
import polars as pl

from akrasia import plots
from akrasia.agents import MODELS
from akrasia.compare import (
    bootstrap_shares,
    multinomial_baseline,
    multinomial_baseline_eb,
)
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.policy_tables import grid

KEYS = ["code_module", "code_presentation", "id_student"]
N_BOOT = 2000


def wide(fits, col, suffix=""):
    f = fits.filter((pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    w = f.pivot(on="model", index=KEYS + ["days_test"], values=col)
    return w.rename({m: f"{m}{suffix}" for m in f["model"].unique().to_list()})


def paired(a, b, days, rng):
    """Population per-day difference Σ(a−b)/Σdays with a bootstrap 95 % CI over students."""
    d = a - b
    est = d.sum() / days.sum()
    n = d.size
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        boot[i] = d[idx].sum() / days[idx].sum()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff_ll_per_day": float(est), "ci95": [float(lo), float(hi)], "share_students_a_better": float(np.mean(d > 0))}


if __name__ == "__main__":
    cfg = load_config("models")
    rng = np.random.default_rng(cfg["seed"])
    fits = pl.read_parquet(path("results/fits.parquet"))
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    E = wide(fits, "eb_ll_test")
    M = wide(fits, "ll_test", "_mle").drop("days_test")
    df = E.join(M, on=KEYS)
    nb = path("results/fits_nobias.parquet")
    d1 = path("results/fits_delta1.parquet")
    if nb.exists():
        df = df.join(wide(pl.read_parquet(nb), "eb_ll_test", "_nobias").drop("days_test"), on=KEYS)
    if d1.exists():
        df = df.join(wide(pl.read_parquet(d1), "eb_ll_test", "_delta1").drop("days_test"), on=KEYS)
    ur = path("results/fits_urg.parquet")
    if ur.exists():   # fifth competitor (prereg A6)
        df = df.join(wide(pl.read_parquet(ur), "eb_ll_test").drop("days_test"), on=KEYS)
    base = multinomial_baseline(traj).select(KEYS + [pl.col("ll_test").alias("BASE")])
    base_eb = multinomial_baseline_eb(traj).select(KEYS + [pl.col("ll_test").alias("BASE_EB")])
    df = df.join(base, on=KEYS).join(base_eb, on=KEYS)
    days = df["days_test"].to_numpy()
    col = lambda c: df[c].to_numpy()

    pop = {c: float(col(c).sum() / days.sum()) for c in df.columns if c not in KEYS + ["days_test"]}
    tests = {
        "H5_QHN_minus_EXP": paired(col("QHN"), col("EXP"), days, rng),
        "QHS_minus_EXP": paired(col("QHS"), col("EXP"), days, rng),
        "QHN_minus_QHS": paired(col("QHN"), col("QHS"), days, rng),
        "HYP_minus_EXP": paired(col("HYP"), col("EXP"), days, rng),
        "best_agent_minus_pooled_baseline": None,
    }
    best = max(MODELS, key=lambda m: pop[m])
    tests["best_agent_minus_pooled_baseline"] = {"agent": best, **paired(col(best), col("BASE_EB"), days, rng)}
    if ur.exists():
        tests["A6_URG_minus_best_discounting"] = {"best_discounting": best, **paired(col("URG"), col(best), days, rng)}
    if nb.exists():
        tests["H6_weekday_bias"] = {m: paired(col(m), col(f"{m}_nobias"), days, rng) for m in MODELS}
    if d1.exists():
        tests["H7_free_delta"] = {m: paired(col(m), col(f"{m}_delta1"), days, rng) for m in ("QHN", "QHS")}
    verdict = lambda r: "supported" if r["ci95"][0] > 0 else ("contradicted" if r["ci95"][1] < 0 else "inconclusive")
    verdicts = {"H5": verdict(tests["H5_QHN_minus_EXP"])}
    if nb.exists():
        verdicts["H6"] = "supported" if all(r["ci95"][0] > 0 for r in tests["H6_weekday_bias"].values()) else "not supported"
    if d1.exists():
        verdicts["H7"] = verdict(tests["H7_free_delta"]["QHN"])

    # per module
    mods = []
    for mod in sorted(df["code_module"].unique().to_list()):
        s = df.filter(pl.col("code_module") == mod)
        dd = s["days_test"].sum()
        row = {"code_module": mod, "n": s.height}
        for c in [m for m in MODELS] + ["BASE_EB"] + (["URG"] if "URG" in s.columns else []):
            row[c] = float(s[c].sum() / dd)
        row["best"] = max(MODELS, key=lambda m: row[m])
        mods.append(row)
    by_mod = pl.DataFrame(mods)
    by_mod.write_csv(path("results/exp2_by_module.csv"))

    # per-student winners (reported; not interpretable per A5)
    Wm = np.stack([col(m) for m in MODELS], 1)
    w = (Wm == Wm.max(1, keepdims=True)).astype(float)
    w /= w.sum(1, keepdims=True)
    boot = bootstrap_shares(w, 2000, rng)
    shares = {m: float(w[:, j].mean()) for j, m in enumerate(MODELS)}
    share_ci = {m: np.percentile(boot[:, j], [2.5, 97.5]).tolist() for j, m in enumerate(MODELS)}

    # population distributions of β-δ parameters (EB population weights per module)
    pri = np.load(path("app/priors.npz"))
    prow = []
    for model in ("QHN", "QHS"):
        gr = grid(model, cfg)
        for mod in sorted(fits["code_module"].unique().to_list()):
            pi = pri[f"{mod}_{model}"].astype(np.float64)
            pi /= pi.sum()
            def wq(x, q):
                o = np.argsort(x)
                return float(x[o][np.searchsorted(np.cumsum(pi[o]), q)])  # noqa: B023 (used within this iteration)
            prow.append({"model": model, "code_module": mod,
                         "share_beta_lt_1": float(pi[gr["disc"] < 0.999].sum()),
                         "share_beta_le_0.5": float(pi[gr["disc"] <= 0.5].sum()),
                         "median_beta": wq(gr["disc"], 0.5), "mean_beta": float(pi @ gr["disc"]),
                         "share_delta_lt_1": float(pi[gr["delta"] < 0.999].sum()),
                         "median_delta": wq(gr["delta"], 0.5), "mean_delta": float(pi @ gr["delta"]),
                         "median_f": wq(gr["f"], 0.5), "median_lam": wq(gr["lam"], 0.5)})
    ppar = pl.DataFrame(prow)
    ppar.write_csv(path("results/exp2_population_params.csv"))

    summary = {
        "model_version": cfg.get("version", "v1"),
        "n_units_compared": int(df.height),
        "n_units_total": int(fits.select(KEYS).unique().height),
        "heldout_ll_per_day_population": pop,
        "best_agent_population": best,
        "tests": tests, "verdicts": verdicts,
        "H2_v2_per_student_shares": {"share": shares, "ci95": share_ci,
                                     "status": "not testable (per-student model recovery at chance, prereg A5)"},
        "notes": "EXP vs HYP not distinguishable in population-level recovery (A5); not interpreted.",
    }
    save_json(summary, "results/exp2_summary.json")
    plots.fig2_v2(summary, by_mod, ppar, path("figures"))
    import json
    print(json.dumps({k: summary[k] for k in ("heldout_ll_per_day_population", "verdicts")}, indent=1))
    print(json.dumps(tests, indent=1)[:3000])
    print(by_mod)
    print(ppar)
