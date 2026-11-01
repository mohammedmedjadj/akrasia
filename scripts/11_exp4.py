"""Step 11: Experiment 4 — interim deadlines (SIMULATION; CLAUDE.md §7, prereg H4a–c + A1/A2).

Inputs: results/fits.parquet. Outputs: results/exp4_summary.json, results/exp4_agents.parquet,
results/exp4_by_profile.csv, results/optimal_schedules.csv, results/exp4_observational.csv,
figures/fig4_interim_deadlines.{pdf,png}.
"""
import itertools
import json
import time

import numpy as np
import polars as pl
from scipy import stats

from akrasia import plots
from akrasia.agents import MODELS
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.simulate import even_segments, qhs_expected_value, run_schedule, segments_from_positions

KEYS = ["code_module", "code_presentation", "id_student"]


def boot_mean_ci(x, rng, n_boot=10_000):
    x = x[~np.isnan(x)]
    if x.size == 0:
        return [float("nan")] * 2
    idx = rng.integers(0, x.size, (n_boot, x.size)) if x.size * n_boot < 5e7 else None
    if idx is not None:
        m = x[idx].mean(1)
    else:
        m = np.array([x[rng.integers(0, x.size, x.size)].mean() for _ in range(2000)])
    return np.percentile(m, [2.5, 97.5]).tolist()


def simulate_set(agents: pl.DataFrame, model_col: str | None, fixed_model: str | None, cfg, c, rng) -> pl.DataFrame:
    """agents: one row per unit with columns code_module, kappa, disc, f, lam, (model)."""
    out = []
    H = cfg["horizon"]
    gcols = ["code_module", "kappa"] + ([model_col] if model_col else [])
    groups = agents.sort(gcols + KEYS).group_by(gcols, maintain_order=True)   # deterministic order (seeded RNG)
    for key, g in groups:
        m = fixed_model or key[2]
        kappa = key[1]
        for i in range(0, g.height, 2000):
            sub = g.slice(i, 2000)
            th = {k: sub[k].to_numpy().astype(float) for k in ("disc", "f", "lam")}
            row = sub.select(KEYS + ["disc", "f", "lam"]).with_columns(model=pl.lit(m))
            for s, nd in cfg["scenarios"].items():
                r = run_schedule(m, th, kappa, H, even_segments(H, nd), cfg["n_runs"], rng, c,
                                 cfg["last_days"], cfg["completion_threshold"])
                row = row.with_columns([pl.Series(f"{s}_{k}", v) for k, v in r.items()])
            out.append(row)
    return pl.concat(out)


if __name__ == "__main__":
    t0 = time.time()
    cfg, cfg_m = load_config("simulate"), load_config("models")
    c = float(cfg_m["grid"]["c"]["lo"])
    lam_min = cfg_m["identifiable_region"]["lam_min"]
    rng = np.random.default_rng(cfg["seed"])
    fits = pl.read_parquet(path("results/fits.parquet"))
    base = fits.select(KEYS + ["model", "kappa", "ll_full", "full_disc", "full_f", "full_lam"]).rename(
        {"full_disc": "disc", "full_f": "f", "full_lam": "lam"})
    best = base.sort("ll_full", descending=True).unique(KEYS, keep="first")

    sim_best = simulate_set(best, "model", None, cfg, c, rng).with_columns(set=pl.lit("best"))
    print("best done", f"{time.time() - t0:.0f}s", flush=True)
    sim_qhn = simulate_set(base.filter(pl.col("model") == "QHN"), None, "QHN", cfg, c, rng).with_columns(set=pl.lit("QHN_all"))
    print("QHN done", f"{time.time() - t0:.0f}s", flush=True)
    sim_qhs = simulate_set(base.filter(pl.col("model") == "QHS"), None, "QHS", cfg, c, rng).with_columns(set=pl.lit("QHS_all"))
    print("QHS done", f"{time.time() - t0:.0f}s", flush=True)
    sims = pl.concat([sim_best, sim_qhn, sim_qhs])
    sims = sims.with_columns(benefit_S1=pl.col("S1_completion") - pl.col("S0_completion"),
                             benefit_S2=pl.col("S2_completion") - pl.col("S0_completion"),
                             inside=pl.col("lam") >= lam_min)
    sims.write_parquet(path("results/exp4_agents.parquet"), compression="zstd")

    def summ(d):
        res = {"n": d.height}
        for s in cfg["scenarios"]:
            res[f"{s}_completion"] = float(d[f"{s}_completion"].mean())
            res[f"{s}_mean_reward"] = float(d[f"{s}_mean_reward"].mean())
            res[f"{s}_last_days_share"] = float(d[f"{s}_last_days_share"].drop_nans().mean())
            res[f"{s}_long_run_utility"] = float(d[f"{s}_long_run_utility"].mean())
        for b in ("benefit_S1", "benefit_S2"):
            x = d[b].to_numpy()
            res[b] = float(x.mean()) if x.size else float("nan")
            res[b + "_ci95"] = boot_mean_ci(x, rng)
        return res

    q = sims.filter((pl.col("set") == "QHN_all") & pl.col("inside"))
    h4a_d = q.filter(pl.col("disc") < 1.0)
    h4a = summ(h4a_d)
    h4a["verdict"] = "supported" if (h4a["benefit_S1_ci95"][0] > 0 and h4a["benefit_S2_ci95"][0] > 0) else "not supported"
    h4b_d = sims.filter((pl.col("set") == "best") & (pl.col("model") == "EXP"))
    h4b = summ(h4b_d)
    h4b["verdict"] = "supported" if (h4b["benefit_S1_ci95"][1] < 0.02 and h4b["benefit_S2_ci95"][1] < 0.02) else "not supported"
    # H4c: QHS vs QHN at matched β (common β-quintile edges), inside region
    qs = sims.filter((pl.col("set") == "QHS_all") & pl.col("inside"))
    edges = np.quantile(np.concatenate([q["disc"].to_numpy(), qs["disc"].to_numpy()]), np.linspace(0, 1, 6))
    def qbin(x):
        return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 4)
    h4c = {"quintile_edges_beta": edges.tolist(), "by_quintile": []}
    bq, bs = qbin(q["disc"].to_numpy()), qbin(qs["disc"].to_numpy())
    for sc in ("benefit_S1", "benefit_S2"):
        xq, xs = q[sc].to_numpy(), qs[sc].to_numpy()
        diffs = []
        boots = np.zeros(2000)
        for k in range(5):
            a, b = xs[bs == k], xq[bq == k]
            if a.size == 0 or b.size == 0:
                continue
            diffs.append(a.mean() - b.mean())
            h4c["by_quintile"].append({"scenario": sc, "quintile": k, "n_QHS": int(a.size), "n_QHN": int(b.size),
                                       "benefit_QHS": float(a.mean()), "benefit_QHN": float(b.mean())})
            boots += np.array([a[rng.integers(0, a.size, a.size)].mean() - b[rng.integers(0, b.size, b.size)].mean()
                               for _ in range(2000)])
        nq = len(diffs)
        h4c[sc] = {"pooled_diff_QHS_minus_QHN": float(np.mean(diffs)),
                   "ci95": np.percentile(boots / nq, [2.5, 97.5]).tolist()}
    h4c["verdict"] = "supported" if all(h4c[s]["ci95"][1] < 0 for s in ("benefit_S1", "benefit_S2")) else "not supported"

    # S3 — self-chosen deadlines for sophisticated agents (QHS_all, all units)
    qhs_all = base.filter(pl.col("model") == "QHS")
    choice = []
    for (mod, kappa), g in qhs_all.sort(["code_module"] + KEYS).group_by(["code_module", "kappa"], maintain_order=True):
        th = {k: g[k].to_numpy().astype(float) for k in ("disc", "f", "lam")}
        W = np.column_stack([qhs_expected_value(th, kappa, cfg["horizon"], even_segments(cfg["horizon"], nd), c)
                             for nd in cfg["scenarios"].values()])
        choice.append(g.select(KEYS).with_columns(chosen=pl.Series(np.array(list(cfg["scenarios"]))[W.argmax(1)])))
    choice = pl.concat(choice)
    s3 = choice.join(sims.filter(pl.col("set") == "QHS_all"), on=KEYS)
    s3_comp = np.select([s3["chosen"] == s for s in cfg["scenarios"]],
                        [s3[f"{s}_completion"].to_numpy() for s in cfg["scenarios"]])
    S3 = {"share_choosing": {s: float((choice["chosen"] == s).mean()) for s in cfg["scenarios"]},
          "completion_self_chosen": float(s3_comp.mean()), "completion_S0": float(s3["S0_completion"].mean())}

    # by profile: discount quintile × model (best-fitting model per unit)
    prof = []
    for m in MODELS:
        d = sims.filter((pl.col("set") == "best") & (pl.col("model") == m))
        if d.height < 10:
            continue
        e = np.unique(np.quantile(d["disc"].to_numpy(), np.linspace(0, 1, 6)))
        b = np.clip(np.searchsorted(e, d["disc"].to_numpy(), side="right") - 1, 0, len(e) - 2)
        d = d.with_columns(quintile=pl.Series(b))
        prof.append(d.group_by("model", "quintile").agg(
            pl.len().alias("n"), pl.col("disc").median().alias("disc_median"), pl.col("f").median().alias("f_median"),
            pl.col("lam").median().alias("lam_median"), pl.col("S0_completion").mean(), pl.col("S1_completion").mean(),
            pl.col("S2_completion").mean(), pl.col("benefit_S1").mean(), pl.col("benefit_S2").mean()))
    prof = pl.concat(prof).sort("model", "quintile")
    prof.write_csv(path("results/exp4_by_profile.csv"))

    # optimal schedules per profile (representative = median parameters of the cell; κ = median κ)
    oc = cfg["optimal_schedule"]
    kappa_ref = float(best["kappa"].median())
    schedules = [()] + [p for k in range(1, oc["max_interim"] + 1) for p in itertools.combinations(oc["interim_positions"], k)]
    rows = []
    for r in prof.iter_rows(named=True):
        th = {"disc": np.array([r["disc_median"]]), "f": np.array([r["f_median"]]), "lam": np.array([r["lam_median"]])}
        comp = []
        for sch in schedules:
            o = run_schedule(r["model"], th, kappa_ref, cfg["horizon"], segments_from_positions(cfg["horizon"], sch),
                             oc["n_runs"], rng, c, cfg["last_days"], cfg["completion_threshold"])
            comp.append(float(o["completion"][0]))
        j = int(np.argmax(comp))
        rows.append({"model": r["model"], "quintile": r["quintile"], "disc": r["disc_median"], "f": r["f_median"],
                     "lam": r["lam_median"], "kappa": kappa_ref, "best_schedule_interim_days": list(schedules[j]),
                     "n_deadlines": len(schedules[j]) + 1, "completion_best": comp[j], "completion_single": comp[0]})
    pl.DataFrame(rows).with_columns(pl.col("best_schedule_interim_days").list.eval(pl.element().cast(pl.Utf8)).list.join(" ")).write_csv(
        path("results/optimal_schedules.csv"))

    # observational check (indicative only, not causal): presentations with different spacing
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    obs = traj.group_by("code_module", "code_presentation").agg(
        n_windows=pl.col("deadline").n_unique(), mean_window_length=pl.col("length_raw").mean(),
        last3_share=pl.col("effort").list.tail(3).list.sum().sum() / pl.col("total_effort").sum(),
        uniform_baseline=(3 / pl.col("H")).mean(),
        submit_rate=pl.col("submitted").mean()).sort("code_module", "code_presentation")
    # rush ratio = last-3-days share relative to uniform effort (removes the mechanical 3/H effect)
    obs = obs.with_columns(rush_ratio=pl.col("last3_share") / pl.col("uniform_baseline"))
    obs.write_csv(path("results/exp4_observational.csv"))
    rho = stats.spearmanr(obs["mean_window_length"], obs["rush_ratio"])
    rho_raw = stats.spearmanr(obs["mean_window_length"], obs["last3_share"])
    rho2 = stats.spearmanr(obs["mean_window_length"], obs["submit_rate"])
    summary = {
        "note": "SIMULATION of calibrated agents; not evidence about the effect of deadlines on people.",
        "c_fixed": c, "lam_min": lam_min, "n_runs": cfg["n_runs"],
        "all_agents_best_model": summ(sims.filter(pl.col("set") == "best")),
        "by_best_model": {m: summ(sims.filter((pl.col("set") == "best") & (pl.col("model") == m))) for m in MODELS},
        "QHN_all_sensitivity": summ(sims.filter(pl.col("set") == "QHN_all")),
        "H4a_QHN_inside_beta_lt_1": h4a, "H4b_EXP_best": h4b, "H4c": h4c, "S3_self_chosen_QHS": S3,
        "observational": {"n_presentations": obs.height,
                          "spearman_window_length_vs_rush_ratio": [float(rho.statistic), float(rho.pvalue)],
                          "spearman_window_length_vs_last3_share_raw_mechanical": [float(rho_raw.statistic), float(rho_raw.pvalue)],
                          "spearman_window_length_vs_submit_rate": [float(rho2.statistic), float(rho2.pvalue)],
                          "caveat": "descriptive across 22 presentations; schedules were not randomised"},
    }
    save_json(summary, "results/exp4_summary.json")
    plots.fig4_interim(sims, lam_min, path("figures"))
    print(json.dumps({k: summary[k] for k in ("H4a_QHN_inside_beta_lt_1", "H4b_EXP_best", "S3_self_chosen_QHS")}, indent=1)[:3000])
    print("H4c", h4c["verdict"], h4c["benefit_S1"], h4c["benefit_S2"])
    print(f"done in {time.time() - t0:.0f}s")
