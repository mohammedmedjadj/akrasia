"""Step 4: Experiment 1 — last-minute rush (CLAUDE.md §5.3).

Writes results/exp1_mean_effort_by_tau.csv, results/exp1_last3_share.csv, results/exp1_clusters.json,
figures/fig1_mean_effort_by_tau.{pdf,png}, figures/fig1b_trajectory_clusters.{pdf,png}.
Cluster names come from configs/data.yaml (experiment1.cluster_names) once chosen after inspection;
before that, clusters are labelled C0..Ck-1.
"""
import time

import numpy as np
import polars as pl

from akrasia import exp1, plots
from akrasia.config import load_config, path
from akrasia.data import save_json

if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config("data")
    c1 = cfg["experiment1"]
    h_max = cfg["windows"]["h_max"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    (path("figures")).mkdir(exist_ok=True)

    by_tau = exp1.mean_by_tau(traj, h_max)
    by_tau.write_csv(path("results/exp1_mean_effort_by_tau.csv"))
    plots.fig1_mean_effort(by_tau, path("figures"), max_tau=h_max - 1)

    share = exp1.last_days_share(traj, c1["last_days"])
    share.write_csv(path("results/exp1_last3_share.csv"))
    print(share)

    X, idx = exp1.normalized_cumulative(traj, n_points=20)
    scores = exp1.choose_k(X, tuple(c1["kmeans_k_range"]), c1["kmeans_sample"], c1["seed"])
    k = max(scores, key=scores.get)
    km = exp1.cluster(X, k, c1["seed"])
    sizes = np.bincount(km.labels_, minlength=k)
    # Stable ordering: sort clusters by the cumulative share reached at mid-window (descending).
    order = np.argsort(-km.cluster_centers_[:, 9])
    centroids = km.cluster_centers_[order]
    sizes = sizes[order]
    names = c1.get("cluster_names") or {}
    names = [names.get(f"k{k}_c{j}", f"C{j}") for j in range(k)]
    labels = np.argsort(order)[km.labels_]
    lab_df = traj[idx].select("code_module").with_columns(cluster=pl.Series(labels))
    by_module = (lab_df.group_by("code_module", "cluster").len()
                 .with_columns(share=pl.col("len") / pl.col("len").sum().over("code_module"))
                 .sort("code_module", "cluster"))
    save_json({
        "n_pairs_clustered": int(len(X)),
        "n_pairs_zero_effort_excluded": int(traj.height - len(X)),
        "n_points_relative_time": 20,
        "silhouette_by_k": scores,
        "k_chosen": int(k),
        "cluster_names": names,
        "cluster_sizes": sizes.tolist(),
        "cluster_share": (sizes / sizes.sum()).tolist(),
        "centroids_cumulative_share": np.round(centroids, 4).tolist(),
        "share_by_module": by_module.to_dicts(),
    }, "results/exp1_clusters.json")
    plots.fig1b_clusters(centroids, sizes, names, path("figures"))
    print("silhouette", scores, "k =", k)
    for j in range(k):
        print(names[j], sizes[j], np.round(centroids[j], 2))
    sub = traj.filter(pl.col("submitted"))["submission_rel_deadline"]
    save_json({"n_submitted": int(sub.len()), "share_not_submitted": float(1 - traj["submitted"].mean()),
               "share_submitted_before_deadline_day": float((sub < 0).mean()),
               "share_submitted_on_deadline_day": float((sub == 0).mean()),
               "share_submitted_late": float((sub > 0).mean()),
               "share_submitted_day_before": float((sub == -1).mean()),
               "median_days_relative_to_deadline": float(sub.median())}, "results/exp1_submission_timing.json")
    print(f"done in {time.time() - t0:.0f}s")
