"""Step 11: Experiment 4 — interim deadlines (SIMULATION; CLAUDE.md §7, prereg H4a–c, A4, A5).

Model v2 (A5 point 4): simulated agents are drawn from each module's fitted empirical-Bayes
population distribution (app/priors.npz) of each model, with the module's κ and weekday bias;
they are not per-student point estimates. 35-day task; S0 one deadline, S1 two, S2 three (evenly
spaced, same total work and reward); S3 self-chosen among S0–S2 for sophisticated agents; optimal
schedules per (model × discount quintile) profile.

Outputs: results/exp4_summary.json, results/exp4_agents.parquet, results/exp4_by_profile.csv,
results/optimal_schedules.csv, results/exp4_observational.csv, figures/fig4_interim_deadlines.{pdf,png}.
Nothing here is evidence about the effect of deadlines on people (§1.3).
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
from akrasia.policy_tables import grid
from akrasia.simulate import (
    even_segments,
    qhs_expected_value,
    run_schedule,
    segments_from_positions,
)

N_PER_MODULE = 1500        # agents sampled per module × model


def boot_mean_ci(x, rng, n_boot=2000):
    x = x[~np.isnan(x)]
    if x.size == 0:
        return [float("nan")] * 2
    m = np.array([x[rng.integers(0, x.size, x.size)].mean() for _ in range(n_boot)])
    return np.percentile(m, [2.5, 97.5]).tolist()


def sample_agents(model, cfg_m, priors, kappas, biases, rng):
    gr = grid(model, cfg_m)
    rows = []
    for mod in sorted(kappas):
        pi = priors[f"{mod}_{model}"].astype(np.float64)
        idx = rng.choice(pi.size, size=N_PER_MODULE, p=pi / pi.sum())
        rows.append(pl.DataFrame({"code_module": mod, "model": model, "theta": idx, "disc": gr["disc"][idx],
                                  "f": gr["f"][idx], "lam": gr["lam"][idx], "delta": gr["delta"][idx],
                                  "kappa": kappas[mod]}))
    return pl.concat(rows)


def simulate_agents(agents, cfg, c, biases, rng):
    out = []
    H = cfg["horizon"]
    for (mod, model), g in agents.sort("code_module", "model").group_by(["code_module", "model"], maintain_order=True):
        th = {k: g[k].to_numpy().astype(float) for k in ("disc", "f", "lam", "delta")}
        row = g
        for s, nd in cfg["scenarios"].items():
            r = run_schedule(model, th, float(g["kappa"][0]), H, even_segments(H, nd), cfg["n_runs"], rng, c,
                             cfg["last_days"], cfg["completion_threshold"], bias7=biases.get(mod))
            row = row.with_columns([pl.Series(f"{s}_{k}", v) for k, v in r.items()])
        out.append(row)
    return pl.concat(out)


if __name__ == "__main__":
    t0 = time.time()
    cfg, cfg_m = load_config("simulate"), load_config("models")
    c = float(cfg_m["grid"]["c"]["lo"])
    rng = np.random.default_rng(cfg["seed"])
    priors = np.load(path("app/priors.npz"))
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    kappas = {m: float(traj.filter(pl.col("code_module") == m)["total_effort"].median())
              for m in sorted(traj["code_module"].unique().to_list())}
    wb_path = path("results/weekday_bias.json")
    biases = json.loads(wb_path.read_text()) if wb_path.exists() else {}
    exp2 = json.loads(path("results/exp2_summary.json").read_text())
    best_model = exp2.get("best_agent_population", "EXP")

    agents = pl.concat([sample_agents(m, cfg_m, priors, kappas, biases, rng) for m in MODELS])
    sims = simulate_agents(agents, cfg, c, biases, rng)
    print("simulated", sims.height, f"{time.time() - t0:.0f}s", flush=True)
    sims = sims.with_columns(benefit_S1=pl.col("S1_completion") - pl.col("S0_completion"),
                             benefit_S2=pl.col("S2_completion") - pl.col("S0_completion"))
    sims.write_parquet(path("results/exp4_agents.parquet"), compression="zstd")

    def summ(d):
        res = {"n": d.height}
        for s in cfg["scenarios"]:
            for k in ("completion", "mean_reward", "long_run_utility"):
                res[f"{s}_{k}"] = float(d[f"{s}_{k}"].mean())
            res[f"{s}_last_days_share"] = float(d[f"{s}_last_days_share"].drop_nans().mean())
        for b in ("benefit_S1", "benefit_S2"):
            x = d[b].to_numpy()
            res[b] = float(x.mean()) if x.size else float("nan")
            res[b + "_ci95"] = boot_mean_ci(x, rng)
        return res

    q = sims.filter(pl.col("model") == "QHN")
    h4a = summ(q.filter(pl.col("disc") < 0.999))
    h4a["verdict"] = "supported" if (h4a["benefit_S1_ci95"][0] > 0 and h4a["benefit_S2_ci95"][0] > 0) else "not supported"
    h4b = summ(sims.filter(pl.col("model") == "EXP"))
    h4b["verdict"] = "supported" if (h4b["benefit_S1_ci95"][1] < 0.02 and h4b["benefit_S2_ci95"][1] < 0.02) else "not supported"
    qs = sims.filter(pl.col("model") == "QHS")
    edges = np.quantile(np.concatenate([q["disc"].to_numpy(), qs["disc"].to_numpy()]), np.linspace(0, 1, 6))
    qbin = lambda x: np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 4)
    h4c = {"quintile_edges_beta": edges.tolist(), "by_quintile": []}
    bq, bs = qbin(q["disc"].to_numpy()), qbin(qs["disc"].to_numpy())
    for sc in ("benefit_S1", "benefit_S2"):
        xq, xs = q[sc].to_numpy(), qs[sc].to_numpy()
        diffs, boots = [], np.zeros(1000)
        for k in range(5):
            a, b = xs[bs == k], xq[bq == k]
            if a.size == 0 or b.size == 0:
                continue
            diffs.append(a.mean() - b.mean())
            h4c["by_quintile"].append({"scenario": sc, "quintile": k, "n_QHS": int(a.size), "n_QHN": int(b.size),
                                       "benefit_QHS": float(a.mean()), "benefit_QHN": float(b.mean())})
            boots += np.array([a[rng.integers(0, a.size, a.size)].mean() - b[rng.integers(0, b.size, b.size)].mean()
                               for _ in range(1000)])
        h4c[sc] = {"pooled_diff_QHS_minus_QHN": float(np.mean(diffs)),
                   "ci95": np.percentile(boots / max(len(diffs), 1), [2.5, 97.5]).tolist()}
    h4c["verdict"] = "supported" if all(h4c[s]["ci95"][1] < 0 for s in ("benefit_S1", "benefit_S2")) else "not supported"

    # S3 — self-chosen deadlines (sophisticated agents)
    choice = []
    for mod, g in qs.sort("code_module").group_by("code_module", maintain_order=True):
        mod = mod[0] if isinstance(mod, tuple) else mod
        th = {k: g[k].to_numpy().astype(float) for k in ("disc", "f", "lam", "delta")}
        W = np.column_stack([qhs_expected_value(th, kappas[mod], cfg["horizon"], even_segments(cfg["horizon"], nd), c,
                                                bias7=biases.get(mod)) for nd in cfg["scenarios"].values()])
        ch = np.array(list(cfg["scenarios"]))[W.argmax(1)]
        comp = np.select([ch == s for s in cfg["scenarios"]], [g[f"{s}_completion"].to_numpy() for s in cfg["scenarios"]])
        choice.append(pl.DataFrame({"chosen": ch, "completion": comp, "S0": g["S0_completion"].to_numpy()}))
    choice = pl.concat(choice)
    S3 = {"share_choosing": {s: float((choice["chosen"] == s).mean()) for s in cfg["scenarios"]},
          "completion_self_chosen": float(choice["completion"].mean()), "completion_S0": float(choice["S0"].mean())}

    # profiles: discount quintile × model
    prof = []
    for m in MODELS:
        d = sims.filter(pl.col("model") == m)
        e = np.unique(np.quantile(d["disc"].to_numpy(), np.linspace(0, 1, 6)))
        b = np.clip(np.searchsorted(e, d["disc"].to_numpy(), side="right") - 1, 0, max(len(e) - 2, 0))
        prof.append(d.with_columns(quintile=pl.Series(b)).group_by("model", "quintile").agg(
            pl.len().alias("n"), pl.col("disc").median().alias("disc_median"), pl.col("f").median().alias("f_median"),
            pl.col("lam").median().alias("lam_median"), pl.col("delta").median().alias("delta_median"),
            pl.col("S0_completion").mean(), pl.col("S1_completion").mean(), pl.col("S2_completion").mean(),
            pl.col("benefit_S1").mean(), pl.col("benefit_S2").mean()))
    prof = pl.concat(prof).sort("model", "quintile")
    prof.write_csv(path("results/exp4_by_profile.csv"))

    # optimal schedules per profile (representative = median parameters; κ = median κ; no weekday bias)
    oc = cfg["optimal_schedule"]
    kappa_ref = float(np.median(list(kappas.values())))
    schedules = [()] + [p for k in range(1, oc["max_interim"] + 1) for p in itertools.combinations(oc["interim_positions"], k)]
    rows = []
    for r in prof.iter_rows(named=True):
        th = {"disc": np.array([r["disc_median"]]), "f": np.array([r["f_median"]]), "lam": np.array([r["lam_median"]]),
              "delta": np.array([r["delta_median"]])}
        comp = [float(run_schedule(r["model"], th, kappa_ref, cfg["horizon"], segments_from_positions(cfg["horizon"], sch),
                                   oc["n_runs"], rng, c, cfg["last_days"], cfg["completion_threshold"])["completion"][0])
                for sch in schedules]
        j = int(np.argmax(comp))
        rows.append({"model": r["model"], "quintile": r["quintile"], "disc": r["disc_median"], "delta": r["delta_median"],
                     "f": r["f_median"], "lam": r["lam_median"], "kappa": kappa_ref,
                     "best_schedule_interim_days": " ".join(map(str, schedules[j])), "n_deadlines": len(schedules[j]) + 1,
                     "completion_best": comp[j], "completion_single": comp[0]})
    pl.DataFrame(rows).write_csv(path("results/optimal_schedules.csv"))

    # observational check (indicative only, not causal)
    obs = traj.group_by("code_module", "code_presentation").agg(
        n_windows=pl.col("deadline").n_unique(), mean_window_length=pl.col("length_raw").mean(),
        last3_share=pl.col("effort").list.tail(3).list.sum().sum() / pl.col("total_effort").sum(),
        uniform_baseline=(3 / pl.col("H")).mean(),
        submit_rate=pl.col("submitted").mean()).sort("code_module", "code_presentation")
    obs = obs.with_columns(rush_ratio=pl.col("last3_share") / pl.col("uniform_baseline"))
    obs.write_csv(path("results/exp4_observational.csv"))
    rho = stats.spearmanr(obs["mean_window_length"], obs["rush_ratio"])
    rho2 = stats.spearmanr(obs["mean_window_length"], obs["submit_rate"])
    summary = {
        "note": "SIMULATION of agents drawn from fitted population distributions; not evidence about people.",
        "model_version": cfg_m.get("version"), "c_fixed": c, "n_per_module_per_model": N_PER_MODULE,
        "n_runs": cfg["n_runs"], "population_best_model": best_model,
        "population_best_model_agents": summ(sims.filter(pl.col("model") == best_model)),
        "by_model": {m: summ(sims.filter(pl.col("model") == m)) for m in MODELS},
        "H4a_QHN_beta_lt_1": h4a, "H4b_EXP": h4b, "H4c": h4c, "S3_self_chosen_QHS": S3,
        "observational": {"n_presentations": obs.height,
                          "spearman_window_length_vs_rush_ratio": [float(rho.statistic), float(rho.pvalue)],
                          "spearman_window_length_vs_submit_rate": [float(rho2.statistic), float(rho2.pvalue)],
                          "caveat": "descriptive across 22 presentations; schedules were not randomised"},
    }
    save_json(summary, "results/exp4_summary.json")
    plots.fig4_interim_v2(sims, path("figures"))
    print(json.dumps({k: summary[k] for k in ("H4a_QHN_beta_lt_1", "H4b_EXP", "S3_self_chosen_QHS")}, indent=1)[:2500])
    print("H4c", h4c["verdict"], h4c["benefit_S1"], h4c["benefit_S2"])
    print(f"done in {time.time() - t0:.0f}s")
