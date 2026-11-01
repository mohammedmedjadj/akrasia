"""Figures. Vector PDF, grayscale-readable (line styles + markers), labelled axes (CLAUDE.md §9)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

STYLES = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D"), ("-", "v"), ("--", "x"), (":", "P")]
GRAYS = ["0.0", "0.25", "0.45", "0.6", "0.15", "0.35", "0.5"]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.bbox": "tight"})


def save(fig, stem: str, root) -> None:
    for ext in ("pdf", "png"):
        meta = {"CreationDate": None} if ext == "pdf" else {"Software": None}
        fig.savefig(root / f"{stem}.{ext}", dpi=200 if ext == "png" else None, metadata=meta)
    plt.close(fig)


def fig1_mean_effort(df: pl.DataFrame, root, max_tau: int = 34) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for i, m in enumerate(sorted(df["code_module"].unique().to_list())):
        g = df.filter((pl.col("code_module") == m) & (pl.col("tau") <= max_tau)).sort("tau")
        ls, mk = STYLES[i % len(STYLES)]
        x = -g["tau"].to_numpy()
        ax.fill_between(x, g["ci_low"].to_numpy(), g["ci_high"].to_numpy(), color=GRAYS[i], alpha=0.15, lw=0)
        ax.plot(x, g["mean"].to_numpy(), ls=ls, marker=mk, markevery=5, ms=3.5, lw=1.1, color=GRAYS[i], label=m)
    ax.set_xlabel("Days relative to the assessment deadline (0 = deadline day)")
    ax.set_ylabel("Mean daily effort level (0–3)")
    ax.legend(title="Module", ncol=2, frameon=False, fontsize=8)
    ax.set_xlim(-max_tau - 0.5, 0.5)
    save(fig, "fig1_mean_effort_by_tau", root)


def fig1b_clusters(centroids: np.ndarray, sizes: np.ndarray, names: list[str], root) -> None:
    n_points = centroids.shape[1]
    t = np.concatenate([[0.0], np.arange(1, n_points + 1) / n_points])
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.plot([0, 1], [0, 1], color="0.7", lw=0.8, ls=(0, (1, 2)), label="uniform effort")
    order = np.argsort(-sizes)
    total = sizes.sum()
    for j, c in enumerate(order):
        ls, mk = STYLES[j % len(STYLES)]
        y = np.concatenate([[0.0], centroids[c]])
        ax.plot(t, y, ls=ls, marker=mk, markevery=4, ms=4, lw=1.4, color=GRAYS[j],
                label=f"{names[c]} ({100 * sizes[c] / total:.0f} %)")
    ax.set_xlabel("Fraction of the window elapsed")
    ax.set_ylabel("Cumulative share of window effort")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    save(fig, "fig1b_trajectory_clusters", root)
