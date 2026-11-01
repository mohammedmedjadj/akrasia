"""Step 17: what students click on as the deadline approaches (CLAUDE.md §10, "effort cost
heterogeneity by resource type" — descriptive first step).

For every (student, window) pair of the trajectories, study clicks are split by VLE activity type
and indexed by τ (days to deadline). Outputs results/resource_types_by_tau.csv,
results/resource_types_summary.json, figures/fig1c_resource_types.{pdf,png}.
"""
import json

import numpy as np
import polars as pl

from akrasia import plots
from akrasia.config import load_config, path
from akrasia.data import connect, csv

if __name__ == "__main__":
    cfg = load_config("data")
    types = cfg["effort"]["study_activity_types"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet")).select(
        "code_module", "code_presentation", "id_student", "start", "deadline")
    con = connect()
    con.register("pairs", traj.to_arrow())
    tl = ", ".join(f"'{t}'" for t in types)
    df = con.sql(f"""
        SELECT v.activity_type, p.deadline - CAST(sv.date AS INTEGER) AS tau, CAST(sum(sv.sum_click) AS DOUBLE) AS clicks
        FROM {csv('studentVle')} sv
        JOIN {csv('vle')} v USING (id_site, code_module, code_presentation)
        JOIN pairs p ON p.code_module = sv.code_module AND p.code_presentation = sv.code_presentation
             AND p.id_student = CAST(sv.id_student AS BIGINT)
             AND CAST(sv.date AS INTEGER) BETWEEN p.start AND p.deadline
        WHERE v.activity_type IN ({tl})
        GROUP BY ALL ORDER BY tau, activity_type""").pl()
    df = df.with_columns(share=pl.col("clicks") / pl.col("clicks").sum().over("tau"))
    df.write_csv(path("results/resource_types_by_tau.csv"))
    far = df.filter(pl.col("tau") >= 7).group_by("activity_type").agg(pl.col("clicks").sum())
    near = df.filter(pl.col("tau") <= 2).group_by("activity_type").agg(pl.col("clicks").sum())
    far = dict(zip(far["activity_type"], far["clicks"] / far["clicks"].sum()))
    near = dict(zip(near["activity_type"], near["clicks"] / near["clicks"].sum()))
    summary = {"share_far_tau_ge_7": {k: float(v) for k, v in far.items()},
               "share_near_tau_le_2": {k: float(v) for k, v in near.items()},
               "ratio_near_over_far": {k: float(near[k] / far[k]) for k in far if k in near}}
    path("results/resource_types_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    plots.fig1c_resource_types(df, path("figures"))
    print(json.dumps(summary, indent=1))
