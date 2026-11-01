"""Step 6: parameter recovery and model recovery (CLAUDE.md §6.5). Must pass before fitting real data.

Writes results/recovery_params.json, results/recovery_params_samples.csv, results/recovery_models.json,
figures/recovery.{pdf,png}.
"""
import time

import numpy as np
import polars as pl

from akrasia import plots
from akrasia.agents import MODELS
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.policy_tables import PARAMS, param_name, table
from akrasia.recovery import in_region, model_recovery, parameter_recovery, transform

if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config("models")
    rc, reg = cfg["recovery"], cfg["identifiable_region"]
    rng = np.random.default_rng(cfg["seed"])
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == rc["module"])
    H_pool = traj["H"].to_numpy()
    kappa = float(traj["total_effort"].median())
    tables, out, samples = {}, {"module": rc["module"], "kappa": kappa, "models": {}}, []
    for m in MODELS:
        tables[m], gr = table(m, kappa, cfg)
        res = parameter_recovery(m, tables[m], gr, kappa, H_pool, cfg, rc["n_agents"], rc["n_windows"], rng)
        rec = {k: np.array(v) for k, v in res["recovered"].items()}
        tru = {k: np.array(v) for k, v in res["true"].items()}
        inside = in_region(rec["c"], rec["lam"], rec["f"], reg)
        kind = cfg["grid"][param_name(m, "disc")]["kind"]
        td, rd = transform(tru["disc"], kind), transform(rec["disc"], kind)
        res["identifiable_region"] = {
            "share_inside": float(inside.mean()), "n_inside": int(inside.sum()),
            "pearson_r_disc_inside": float(np.corrcoef(td[inside], rd[inside])[0, 1]),
            "pearson_r_disc_outside": float(np.corrcoef(td[~inside], rd[~inside])[0, 1]),
        }
        for i in range(rc["n_agents"]):
            row = {"model": m, "inside_region": bool(inside[i])}
            for k in PARAMS:
                row[f"true_{k}"], row[f"rec_{k}"] = float(tru[k][i]), float(rec[k][i])
            samples.append(row)
        del res["true"], res["recovered"]
        out["models"][m] = res
        print(m, {k: round(v["pearson_r_sampling_scale"], 2) for k, v in res["params"].items()},
              {k: round(v, 3) for k, v in res["identifiable_region"].items()}, f"{time.time() - t0:.0f}s", flush=True)
    out["target_r"] = rc["target_r"]
    out["passed_full_grid"] = {m: {p: v["pearson_r_sampling_scale"] >= rc["target_r"]
                                   for p, v in out["models"][m]["params"].items() if p != "lam"} for m in MODELS}
    out["passed_disc_inside_identifiable_region"] = {
        m: out["models"][m]["identifiable_region"]["pearson_r_disc_inside"] >= rc["target_r"] for m in MODELS}
    save_json(out, "results/recovery_params.json")
    pl.DataFrame(samples).write_csv(path("results/recovery_params_samples.csv"))

    mr = model_recovery(tables, kappa, H_pool, cfg, rc["n_agents_model_recovery"], rc["n_windows"], rng)
    save_json(mr, "results/recovery_models.json")
    print("model recovery", mr["rows_generating_cols_winning"], round(mr["share_correct"], 3),
          mr["inside_region_true_params"])
    plots.fig_recovery(pl.read_csv(path("results/recovery_params_samples.csv")), mr, cfg, path("figures"))
    print(f"done in {time.time() - t0:.0f}s")
