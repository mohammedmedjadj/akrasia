"""Step 6: parameter recovery and model recovery (CLAUDE.md §6.5). Must pass before fitting real data.

Writes results/recovery_params.json, results/recovery_params_samples.csv, results/recovery_models.json,
figures/recovery.{pdf,png}.
"""
import time

import numpy as np
import polars as pl

from akrasia import plots
from akrasia.agents import DISC_NAME, MODELS
from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.policy_tables import table
from akrasia.recovery import model_recovery, parameter_recovery, transform

if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config("models")
    rc, reg = cfg["recovery"], cfg["identifiable_region"]
    rng = np.random.default_rng(cfg["seed"])
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).filter(pl.col("code_module") == rc["module"])
    H_pool = traj["H"].to_numpy()
    kappa = float(traj["total_effort"].median())
    tables, grids, out, samples = {}, {}, {"module": rc["module"], "kappa": kappa, "models": {}}, []
    for m in MODELS:
        tables[m], grids[m] = table(m, kappa, cfg)
        res = parameter_recovery(m, tables[m], grids[m], kappa, H_pool, cfg, rc["n_agents"], rc["n_windows"], rng)
        rc_c, rc_l = np.array(res["recovered"]["c"]), np.array(res["recovered"]["lam"])
        inside = (rc_l >= reg["lam_min"]) & (rc_c >= reg["c_min"]) & (rc_c <= reg["c_max"])
        name = DISC_NAME[m]
        kind = cfg["grid"][name]["kind"]
        td = transform(name, np.array(res["true"]["disc"]), kind)
        rd = transform(name, np.array(res["recovered"]["disc"]), kind)
        res["identifiable_region"] = {
            "share_inside": float(inside.mean()), "n_inside": int(inside.sum()),
            "pearson_r_disc_inside": float(np.corrcoef(td[inside], rd[inside])[0, 1]),
            "pearson_r_disc_outside": float(np.corrcoef(td[~inside], rd[~inside])[0, 1]),
        }
        for i in range(rc["n_agents"]):
            samples.append({"model": m, "true_disc": res["true"]["disc"][i], "rec_disc": res["recovered"]["disc"][i],
                            "true_c": res["true"]["c"][i], "rec_c": res["recovered"]["c"][i],
                            "true_lam": res["true"]["lam"][i], "rec_lam": res["recovered"]["lam"][i],
                            "inside_region": bool(inside[i])})
        del res["true"], res["recovered"]
        out["models"][m] = res
        print(m, {k: round(v["pearson_r_sampling_scale"], 2) for k, v in res["params"].items()},
              res["identifiable_region"], f"{time.time() - t0:.0f}s", flush=True)
    passed = {m: {p: v["pearson_r_sampling_scale"] >= rc["target_r"] for p, v in out["models"][m]["params"].items()
                  if p != "lam"} for m in MODELS}
    passed_inside = {m: out["models"][m]["identifiable_region"]["pearson_r_disc_inside"] >= rc["target_r"] for m in MODELS}
    out["target_r"] = rc["target_r"]
    out["passed_full_grid"] = passed
    out["passed_disc_inside_identifiable_region"] = passed_inside
    save_json(out, "results/recovery_params.json")
    pl.DataFrame(samples).write_csv(path("results/recovery_params_samples.csv"))

    mr = model_recovery(tables, grids, kappa, H_pool, cfg, rc["n_agents_model_recovery"], rc["n_windows"], rng)
    save_json(mr, "results/recovery_models.json")
    print("model recovery", mr["rows_generating_cols_winning"], mr["share_correct"])
    plots.fig_recovery(pl.read_csv(path("results/recovery_params_samples.csv")), mr, cfg, path("figures"))
    print(f"done in {time.time() - t0:.0f}s")
