"""Step 36: does behaviour drift over a presentation? (descriptive; context for the reliability result)

For student-presentations with ≥ 6 windows, each window's relative position in the student's sequence
(0 = first, 1 = last, rounded to 0.1) vs: share of active days, mean effort level, and rush ratio (share
of window effort in the last 3 days / uniform share 3/H, which adjusts for window length). Per module:
Spearman correlation across students' windows between position and each outcome, and the first-vs-last
window difference. Output: results/drift.json, figures/fig13_drift.{pdf,png}.
"""
import numpy as np
import polars as pl
from scipy import stats

from akrasia import plots
from akrasia.compare import units_for_module
from akrasia.config import path
from akrasia.data import save_json

if __name__ == "__main__":
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    parts = []
    for mod in sorted(traj["code_module"].unique().to_list()):
        t, _ = units_for_module(traj.filter(pl.col("code_module") == mod))
        parts.append(t)
    t = pl.concat(parts).with_columns(nw=pl.len().over("code_module", "unit"))
    t = t.filter(pl.col("nw") >= 6).with_columns(
        pos=(pl.col("rank") / (pl.col("nw") - 1)).round(1),
        act=pl.col("effort").list.eval(pl.element() > 0).list.mean(),
        lvl=pl.col("effort").list.mean(),
        rush=pl.when(pl.col("total_effort") > 0)
        .then(pl.col("effort").list.tail(3).list.sum() / pl.col("total_effort") / (3 / pl.col("H"))))
    # numpy aggregation on a sorted frame: Polars' parallel group-by sums are not bit-reproducible (D-062)
    t = t.sort("code_module", "unit", "rank").rechunk()
    pos_all = t["pos"].to_numpy()
    rows = []
    for p in np.unique(pos_all):
        sel = pos_all == p
        rush = t["rush"].to_numpy()[sel]
        rows.append({"pos": float(p), "act": float(np.mean(t["act"].to_numpy()[sel])),
                     "lvl": float(np.mean(t["lvl"].to_numpy()[sel])), "rush": float(np.nanmean(rush.astype(float))),
                     "n": int(sel.sum())})
    by_pos = pl.DataFrame(rows)
    per_mod = {}
    for mod in sorted(t["code_module"].unique().to_list()):
        g = t.filter(pl.col("code_module") == mod)
        res = {"n_students": int(g["unit"].n_unique())}
        for col in ("act", "lvl", "rush"):
            gg = g.filter(pl.col(col).is_not_null())
            r = stats.spearmanr(gg["pos"].to_numpy(), gg[col].to_numpy())
            first = float(np.mean(gg.filter(pl.col("rank") == 0)[col].to_numpy()))
            last = float(np.mean(gg.filter(pl.col("rank") == pl.col("nw") - 1)[col].to_numpy()))
            res[col] = {"spearman_rho_position": float(r.statistic), "first_window": first, "last_window": last}
        per_mod[mod] = res
    first, last = by_pos.row(0, named=True), by_pos.row(by_pos.height - 1, named=True)
    out = {"min_windows": 6, "n_students": int(t.select("code_module", "unit").n_unique()),
           "by_position": by_pos.to_dicts(), "per_module": per_mod,
           "first_vs_last": {"act": [first["act"], last["act"]], "rush": [first["rush"], last["rush"]]},
           "n_modules_activity_falls": sum(v["act"]["spearman_rho_position"] < 0 for v in per_mod.values()),
           "n_modules_rush_rises": sum(v["rush"]["spearman_rho_position"] > 0 for v in per_mod.values())}
    save_json(out, "results/drift.json")
    plots.fig13_drift(out, path("figures"))
    print(by_pos)
    print({m: (round(v["act"]["spearman_rho_position"], 2), round(v["rush"]["spearman_rho_position"], 2)) for m, v in per_mod.items()})
