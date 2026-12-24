"""Step 62: reference distributions for the demo, measured on real OULAD assignments.

For the last L days before a deadline (L = 14, 21, 28, 35; windows of at least L days, with some study activity in
those days): the share of effort done in the last 3 days (percentiles and a histogram), and the median and mean
cumulative share of effort by day. Output: results/demo_reference.json (aggregates only).
"""
import numpy as np
import polars as pl

from akrasia.config import path
from akrasia.data import save_json

if __name__ == "__main__":
    t = pl.read_parquet(path("data/processed/trajectories.parquet"), columns=["id_student", "H", "effort"])
    out = {}
    for n in (14, 21, 28, 35):
        w = t.filter(pl.col("H") >= n).with_columns(e=pl.col("effort").list.tail(n)).filter(pl.col("e").list.sum() > 0)
        x = np.array(w["e"].to_list(), float)
        cum = x.cumsum(1) / x.sum(1, keepdims=True)
        last3 = x[:, -3:].sum(1) / x.sum(1)
        hist = np.histogram(last3, bins=np.linspace(0, 1, 21))[0] / len(last3)
        out[str(n)] = {"n_assignments": len(last3), "n_students": w["id_student"].n_unique(),
                       "last3_median": float(np.median(last3)), "last3_mean": float(last3.mean()),
                       "last3_percentiles": np.round(np.percentile(last3, np.arange(101)), 5).tolist(),
                       "last3_histogram_5pct_bins": np.round(hist, 5).tolist(),
                       "mean_cumulative_share": np.round(cum.mean(0), 4).tolist()}
        print(n, {k: v for k, v in out[str(n)].items() if not isinstance(v, list)})
    save_json(out, "results/demo_reference.json")
