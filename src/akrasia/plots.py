"""Figures. Vector PDF, grayscale-readable (line styles + markers), labelled axes (CLAUDE.md §9)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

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


def fig_recovery(samples: pl.DataFrame, mr: dict, cfg: dict, root) -> None:
    """Panels 1-4: true vs recovered discount parameter per model (filled = inside identifiable
    region). Panel 5: model-recovery confusion matrix (row-normalised)."""
    from akrasia.agents import MODELS
    from akrasia.policy_tables import param_name
    from akrasia.recovery import SCALE_LABEL, transform

    fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.8))
    for i, m in enumerate(MODELS):
        ax = axes[i]
        s = samples.filter(pl.col("model") == m)
        name = param_name(m, "disc")
        kind = cfg["grid"][name]["kind"]
        t = transform(s["true_disc"].to_numpy(), kind)
        r = transform(s["rec_disc"].to_numpy(), kind)
        ins = s["inside_region"].to_numpy()
        jitter = np.random.default_rng(0).normal(0, 0.01 * (r.max() - r.min() + 1e-9), r.size)
        ax.scatter(t[~ins], r[~ins] + jitter[~ins], s=4, facecolors="none", edgecolors="0.6", lw=0.4,
                   label="outside region")
        ax.scatter(t[ins], r[ins] + jitter[ins], s=4, color="0.1", label="inside region")
        lo, hi = t.min(), t.max()
        ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.6, ls="--")
        lab = {"log": f"log {name}", "log(1-delta)": "log(1 − δ)", "raw": name}[SCALE_LABEL[kind]]
        ax.set_title(m, fontsize=9)
        ax.set_xlabel(f"true {lab}")
        if i == 0:
            ax.set_ylabel("recovered")
            ax.legend(frameon=False, fontsize=6, loc="upper left")
    ax = axes[4]
    M = np.array(mr["rows_generating_cols_winning"], dtype=float)
    P = M / M.sum(axis=1, keepdims=True)
    ax.imshow(P, cmap="Greys", vmin=0, vmax=1)
    for a in range(4):
        for b in range(4):
            ax.text(b, a, f"{P[a, b]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if P[a, b] > 0.5 else "black")
    ax.set_xticks(range(4), MODELS, fontsize=7)
    ax.set_yticks(range(4), MODELS, fontsize=7)
    ax.set_xlabel("winning model (held-out LL)")
    ax.set_ylabel("generating model")
    ax.set_title("Model recovery", fontsize=9)
    fig.tight_layout()
    save(fig, "recovery", root)


def fig2_model_comparison(main: dict, secondary: dict, by_mod: pl.DataFrame, root) -> None:
    """Left: share of students best fit by each model (95 % bootstrap CI), all units and units
    inside the identifiable region. Right: shares per module (stacked)."""
    from akrasia.agents import MODELS

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.2), gridspec_kw={"width_ratios": [1, 1.4]})
    x = np.arange(len(MODELS))
    for k, (res, lab, col, off) in enumerate([(main, f"all students (n = {main['n']:,})", "0.25", -0.18),
                                               (secondary, f"λ ≥ 100 (n = {secondary['n']:,})", "0.7", 0.18)]):
        s = np.array([res["share"][m] for m in MODELS])
        lo = np.array([res["ci95"][m][0] for m in MODELS])
        hi = np.array([res["ci95"][m][1] for m in MODELS])
        a1.bar(x + off, s, width=0.36, color=col, edgecolor="black", lw=0.5, label=lab,
               hatch=None if k == 0 else "///")
        a1.errorbar(x + off, s, yerr=[s - lo, hi - s], fmt="none", ecolor="black", lw=0.8, capsize=2)
    a1.axhline(0.25, color="0.5", ls=":", lw=0.8)
    a1.set_xticks(x, MODELS)
    a1.set_ylabel("Share of students best fit\n(held-out log-likelihood)")
    a1.legend(frameon=False, fontsize=7)
    mods = by_mod["code_module"].to_list()
    bottom = np.zeros(len(mods))
    hatches = [None, "///", "...", "xxx"]
    grays = ["0.2", "0.5", "0.75", "0.95"]
    for j, m in enumerate(MODELS):
        v = by_mod[m].to_numpy()
        a2.bar(mods, v, bottom=bottom, color=grays[j], edgecolor="black", lw=0.5, hatch=hatches[j], label=m)
        bottom += v
    a2.set_ylabel("Share of students")
    a2.set_xlabel("Module")
    a2.legend(frameon=False, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    a2.set_ylim(0, 1)
    fig.tight_layout()
    save(fig, "fig2_model_comparison", root)


def fig_zm_validation(fits: pl.DataFrame, lam_min: float, root) -> None:
    """Fitted discount parameter (QHN β, HYP log k) vs lab ln k, Zhang & Ma students."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, (m, tr, lab) in zip(axes, [("QHN", lambda v: v, "fitted β (QHN)"),
                                       ("HYP", np.log, "fitted log k (HYP)")]):
        d = fits.filter(pl.col("model") == m)
        ins = (d["lam"] >= lam_min).to_numpy()
        x, y = d["lnk_lab"].to_numpy(), tr(d["disc"].to_numpy())
        ax.scatter(x[~ins], y[~ins], s=10, facecolors="none", edgecolors="0.55", lw=0.6, label=f"λ < {lam_min:g}")
        ax.scatter(x[ins], y[ins], s=10, color="0.1", label=f"λ ≥ {lam_min:g}")
        ax.set_xlabel("lab discount rate ln k (Zhang & Ma)")
        ax.set_ylabel(lab)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig_zm_validation", root)


def fig4_interim(sims: pl.DataFrame, lam_min: float, root) -> None:
    """Left: simulated benefit of interim deadlines (completion difference vs one deadline) as a
    function of fitted β (QHN fits, λ ≥ lam_min). Right: mean benefit by best-fitting model."""
    from akrasia.agents import MODELS

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.2))
    q = sims.filter((pl.col("set") == "QHN_all") & (pl.col("lam") >= lam_min))
    for (sc, lab, ls, mk) in [("benefit_S1", "2 deadlines (S1)", "-", "o"), ("benefit_S2", "3 deadlines (S2)", "--", "s")]:
        g = q.group_by("disc").agg(pl.col(sc).mean().alias("m"), pl.col(sc).std().alias("s"), pl.len().alias("n")).filter(
            pl.col("n") >= 20).sort("disc")
        x, m = g["disc"].to_numpy(), g["m"].to_numpy()
        se = g["s"].to_numpy() / np.sqrt(g["n"].to_numpy())
        a1.plot(x, 100 * m, ls=ls, marker=mk, ms=3.5, color="0.15", label=lab)
        a1.fill_between(x, 100 * (m - 1.96 * se), 100 * (m + 1.96 * se), color="0.7", alpha=0.4, lw=0)
    a1.axhline(0, color="0.5", lw=0.6, ls=":")
    a1.set_xlabel("fitted present bias β (QHN; lower = more present-biased)")
    a1.set_ylabel("Δ completion vs one deadline (pp)")
    a1.legend(frameon=False, fontsize=7)
    b = sims.filter(pl.col("set") == "best")
    x = np.arange(len(MODELS))
    for k, (sc, h, off) in enumerate([("benefit_S1", None, -0.18), ("benefit_S2", "///", 0.18)]):
        vals = [100 * b.filter(pl.col("model") == m)[sc].mean() if b.filter(pl.col("model") == m).height else 0 for m in MODELS]
        a2.bar(x + off, vals, width=0.36, color="0.6" if k else "0.3", edgecolor="black", lw=0.5, hatch=h,
               label=["S1", "S2"][k])
    a2.axhline(0, color="0.5", lw=0.6)
    a2.set_xticks(x, MODELS)
    a2.set_ylabel("mean Δ completion (pp)")
    a2.set_xlabel("best-fitting model")
    a2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig4_interim_deadlines", root)


def fig3_ppc(ppc: pl.DataFrame, root) -> None:
    """Posterior predictive check: observed mean effort by τ vs the hierarchical models'
    one-step-ahead prediction, pooled over modules (weighted by days)."""
    from akrasia.agents import MODELS

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    g = ppc.with_columns(o=pl.col("observed") * pl.col("n_days"), p=pl.col("predicted_eb") * pl.col("n_days"))
    obs = g.filter(pl.col("model") == MODELS[0]).group_by("tau").agg(pl.col("o").sum() / pl.col("n_days").sum()).sort("tau")
    ax.plot(-obs["tau"].to_numpy(), obs["o"].to_numpy(), color="black", lw=2.0, label="observed")
    for j, m in enumerate(MODELS):
        p = g.filter(pl.col("model") == m).group_by("tau").agg(pl.col("p").sum() / pl.col("n_days").sum()).sort("tau")
        ls, mk = STYLES[j + 1]
        ax.plot(-p["tau"].to_numpy(), p["p"].to_numpy(), ls=ls, marker=mk, markevery=5, ms=3.5, lw=1.0,
                color=GRAYS[j + 1], label=f"{m} (predicted)")
    ax.set_xlabel("Days relative to the deadline (0 = deadline day)")
    ax.set_ylabel("Mean daily effort level (0–3)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig3_ppc", root)


def fig5_learned_discount(cv: pl.DataFrame, root) -> None:
    """Learned discount curve D(s) per module (thin) and its mean (thick) vs the median fitted
    exponential, hyperbolic and β-δ curves (averaged over modules)."""
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for mod in sorted(cv["code_module"].unique().to_list()):
        g = cv.filter((pl.col("code_module") == mod) & (pl.col("curve") == "learned")).sort("s")
        ax.plot(g["s"], g["D"], color="0.75", lw=0.7)
    for j, (k, lab) in enumerate([("learned", "learned (mean of modules)"), ("EXP", "exponential δ^s"),
                                  ("HYP", "hyperbolic 1/(1+ks)"), ("QHN", "β-δ (δ = 1)")]):
        g = cv.filter(pl.col("curve") == k).group_by("s").agg(pl.col("D").mean()).sort("s")
        ls, mk = STYLES[j]
        ax.plot(g["s"], g["D"], ls=ls, marker=mk, markevery=5, ms=3.5, lw=2.0 if k == "learned" else 1.1,
                color="0.0" if k == "learned" else GRAYS[j], label=lab)
    ax.set_xlabel("days ahead s")
    ax.set_ylabel("discount weight D(s)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig5_learned_discount", root)


def fig2_v2(summary: dict, by_mod: pl.DataFrame, ppar: pl.DataFrame, root) -> None:
    """Model v2. Left: population held-out log-likelihood per day relative to EXP, per module.
    Right: module population distribution of the β-δ parameters (QHN): share of students with
    β < 1 and with δ < 1."""
    from akrasia.agents import MODELS

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw={"width_ratios": [1.4, 1]})
    mods = by_mod["code_module"].to_list()
    x = np.arange(len(mods))
    others = [m for m in MODELS if m != "EXP"] + (["URG"] if "URG" in by_mod.columns else []) + ["BASE_EB"]
    hatches = [None, "///", "...", "\\\\", "xxx"]
    grays = ["0.25", "0.55", "0.8", "0.4", "1.0"]
    wdt = 0.8 / len(others)
    for j, m in enumerate(others):
        v = 1000 * (by_mod[m].to_numpy() - by_mod["EXP"].to_numpy())
        a1.bar(x - 0.4 + wdt * (j + 0.5), v, width=wdt, color=grays[j], edgecolor="black", lw=0.5,
               hatch=hatches[j], label="pooled baseline" if m == "BASE_EB" else m)
    a1.axhline(0, color="black", lw=0.6)
    a1.set_xticks(x, mods)
    a1.set_xlabel("Module")
    a1.set_ylabel("Held-out log-lik per day vs EXP\n(×10⁻³ nats; > 0 = better)")
    a1.legend(frameon=False, fontsize=7, ncol=2)
    q = ppar.filter(pl.col("model") == "QHN").sort("code_module")
    xm = np.arange(q.height)
    a2.bar(xm - 0.2, q["share_beta_lt_1"].to_numpy(), width=0.4, color="0.3", edgecolor="black", lw=0.5, label="β < 1")
    a2.bar(xm + 0.2, q["share_delta_lt_1"].to_numpy(), width=0.4, color="0.75", edgecolor="black", lw=0.5,
           hatch="///", label="δ < 1")
    a2.set_xticks(xm, q["code_module"].to_list())
    a2.set_ylim(0, 1)
    a2.set_ylabel("Share of the module population\n(EB, naive β-δ agent)")
    a2.set_xlabel("Module")
    a2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig2_model_comparison", root)


def fig1c_resource_types(df: pl.DataFrame, root, max_tau: int = 34) -> None:
    """Share of study clicks by resource type as a function of days to deadline."""
    d = df.filter(pl.col("tau") <= max_tau)
    types = d.group_by("activity_type").agg(pl.col("clicks").sum()).sort("clicks", descending=True)["activity_type"].to_list()
    taus = np.arange(max_tau, -1, -1)
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    for j, t in enumerate(types):
        g = d.filter(pl.col("activity_type") == t)
        sh = dict(zip(g["tau"].to_list(), g["share"].to_list()))
        ls, mk = STYLES[j % len(STYLES)]
        ax.plot(-taus, [sh.get(int(x), 0) for x in taus], ls=ls, marker=mk, markevery=5, ms=3.5, lw=1.1,
                color=GRAYS[j % len(GRAYS)], label=t)
    ax.set_xlabel("Days relative to the deadline (0 = deadline day)")
    ax.set_ylabel("Share of study clicks")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, "fig1c_resource_types", root)


def fig4_interim_v2(sims: pl.DataFrame, root) -> None:
    """Model v2. Left: simulated benefit of interim deadlines vs present bias β (agents drawn from
    the fitted QHN population distributions). Right: mean benefit by model population."""
    from akrasia.agents import MODELS

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.2))
    q = sims.filter(pl.col("model") == "QHN")
    for (sc, lab, ls, mk) in [("benefit_S1", "2 deadlines (S1)", "-", "o"), ("benefit_S2", "3 deadlines (S2)", "--", "s")]:
        g = q.group_by("disc").agg(pl.col(sc).mean().alias("m"), pl.col(sc).std().alias("s"), pl.len().alias("n")).filter(
            pl.col("n") >= 30).sort("disc")
        x, m = g["disc"].to_numpy(), g["m"].to_numpy()
        se = g["s"].to_numpy() / np.sqrt(g["n"].to_numpy())
        a1.plot(x, 100 * m, ls=ls, marker=mk, ms=3.5, color="0.15", label=lab)
        a1.fill_between(x, 100 * (m - 1.96 * se), 100 * (m + 1.96 * se), color="0.7", alpha=0.4, lw=0)
    a1.axhline(0, color="0.5", lw=0.6, ls=":")
    a1.set_xlabel("present bias β of simulated QHN agents (lower = more present-biased)")
    a1.set_ylabel("Δ completion vs one deadline (pp)")
    a1.legend(frameon=False, fontsize=7)
    x = np.arange(len(MODELS))
    for k, (sc, h, off) in enumerate([("benefit_S1", None, -0.18), ("benefit_S2", "///", 0.18)]):
        vals = [100 * sims.filter(pl.col("model") == m)[sc].mean() for m in MODELS]
        a2.bar(x + off, vals, width=0.36, color="0.6" if k else "0.3", edgecolor="black", lw=0.5, hatch=h,
               label=["S1", "S2"][k])
    a2.axhline(0, color="0.5", lw=0.6)
    a2.set_xticks(x, MODELS)
    a2.set_ylabel("mean Δ completion (pp)")
    a2.set_xlabel("population of simulated agents")
    a2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig4_interim_deadlines", root)


def fig3_ppc_v2(ppc: pl.DataFrame, root) -> None:
    """Generative posterior predictive check (v2): observed vs simulated mean effort by τ, pooled
    over modules (weighted by observed days)."""
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    g = ppc.with_columns(o=pl.col("observed") * pl.col("n_days"), p=pl.col("predicted") * pl.col("n_days"))
    models = [m for m in ("EXP", "HYP", "QHN", "QHS", "URG") if m in ppc["model"].unique().to_list()]
    obs = g.filter(pl.col("model") == models[0]).group_by("tau").agg(pl.col("o").sum() / pl.col("n_days").sum()).sort("tau")
    ax.plot(-obs["tau"].to_numpy(), obs["o"].to_numpy(), color="black", lw=2.2, label="observed")
    for j, m in enumerate(models):
        p = g.filter(pl.col("model") == m).group_by("tau").agg(pl.col("p").sum() / pl.col("n_days").sum()).sort("tau")
        ls, mk = STYLES[(j + 1) % len(STYLES)]
        ax.plot(-p["tau"].to_numpy(), p["p"].to_numpy(), ls=ls, marker=mk, markevery=5, ms=3.5, lw=1.0,
                color=GRAYS[(j + 1) % len(GRAYS)], label=f"{m} (simulated)")
    ax.set_xlabel("Days relative to the deadline (0 = deadline day)")
    ax.set_ylabel("Mean daily effort level (0–3)")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    save(fig, "fig3_ppc", root)


def fig6_data_design(out: dict, root) -> None:
    """Data-design study: individual recovery of QHN parameters (left) and population-level
    detection of present bias (right) as a function of the number of windows per student."""
    d = sorted(out["designs"].items(), key=lambda kv: int(kv[0]))
    mm = out.get("designs_min_max", {})
    nw = np.array([int(k) for k, _ in d])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.2))

    def err(block, key):
        if not mm:
            return None
        lo = [v[block][key] - mm[k][block][key][0] for k, v in d]
        hi = [mm[k][block][key][1] - v[block][key] for k, v in d]
        return [lo, hi]
    for j, (key, lab) in enumerate([("beta", "β"), ("log_1m_delta", "log(1 − δ)"), ("log_f", "log f"), ("log_lam", "log λ")]):
        ls, mk = STYLES[j]
        a1.errorbar(nw, [v["individual_recovery_QHN"][key] for _, v in d], yerr=err("individual_recovery_QHN", key),
                    ls=ls, marker=mk, color=GRAYS[j], label=lab, capsize=2, lw=1.1)
    a1.axhline(0.7, color="0.5", ls=":", lw=0.8)
    a1.axvline(6, color="0.7", ls="--", lw=0.8)
    a1.set_xscale("log", base=2)
    a1.set_xticks(nw, [str(x) for x in nw])
    a1.set_xlabel("assessment windows per student (OULAD median: 6)")
    a1.set_ylabel("recovery r (EB posterior mean;\nmean and range of replicates)")
    a1.set_ylim(0, 1)
    a1.legend(frameon=False, fontsize=7)
    a2.errorbar(nw, [v["QHN_generated"]["bootstrap_share_QHN_wins"] for _, v in d],
                yerr=err("QHN_generated", "bootstrap_share_QHN_wins"), marker="o", color="0.1", capsize=2,
                label="truth: present-biased population (power)")
    a2.errorbar(nw, [v["EXP_generated"]["bootstrap_share_QHN_wins"] for _, v in d],
                yerr=err("EXP_generated", "bootstrap_share_QHN_wins"), marker="s", ls="--", color="0.5", capsize=2,
                label="truth: exponential population (false alarm)")
    a2.axvline(6, color="0.7", ls="--", lw=0.8)
    a2.set_xscale("log", base=2)
    a2.set_xticks(nw, [str(x) for x in nw])
    a2.set_ylim(-0.02, 1.02)
    a2.set_xlabel("assessment windows per student")
    a2.set_ylabel("P(QHN preferred over EXP)")
    a2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig6_data_design", root)


def fig7_exp4_mechanism(res: dict, root) -> None:
    """SIMULATION. Change in mean reward with three deadlines instead of one (S2 − S0) over present
    bias β and choice precision λ, for f = 0 and the population median f; contour at 0."""
    betas, lams = np.array(res["betas"]), np.array(res["lams"])
    keys = list(res["maps"])
    fig, axes = plt.subplots(1, len(keys), figsize=(4.0 * len(keys), 3.3), sharey=True)
    vmax = max(np.abs(np.array(res["maps"][k]["delta_mean_reward"])).max() for k in keys)
    for ax, k in zip(np.atleast_1d(axes), keys):
        d = np.array(res["maps"][k]["delta_mean_reward"])
        im = ax.pcolormesh(np.log10(lams), betas, d, cmap="RdGy_r", vmin=-vmax, vmax=vmax, shading="nearest")
        # labelled contours keep the sign readable in grayscale (negative levels dashed)
        lv = [x for x in (-0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1) if d.min() < x < d.max()]
        if lv:
            cs = ax.contour(np.log10(lams), betas, d, levels=lv, colors="black",
                            linewidths=[1.4 if x == 0 else 0.7 for x in lv],
                            linestyles=["--" if x < 0 else "-" for x in lv])
            ax.clabel(cs, fmt=lambda x: f"{x:+.2f}" if x else "0", fontsize=6)
        f = res["f_values"][k]
        ax.set_title(f"start cost f = {f:.2g}", fontsize=9)
        ax.set_xlabel("choice precision log$_{10}$ λ")
        ax.axvline(np.log10(res["fitted_population"]["QHN"]["median_lam"]), color="0.3", ls="--", lw=0.8)
    np.atleast_1d(axes)[0].set_ylabel("present bias β (1 = none)")
    cb = fig.colorbar(im, ax=axes, shrink=0.9)
    cb.set_label("Δ mean reward, 3 deadlines − 1 (simulated)")
    save(fig, "fig7_exp4_mechanism", root)


def fig8_identification(res: dict, root) -> None:
    """Cramér–Rao bound: assignments per student needed for SE(β) ≤ 0.1 (QHN), by true parameter values."""
    q = [p for p in res["points"] if p["model"] == "QHN"]
    fig, ax = plt.subplots(figsize=(6.2, 3.7))
    combos = sorted({(p["f"], p["lam"]) for p in q})
    f_lo, lam_lo = min(f for f, _ in combos), min(lam for _, lam in combos)
    for j, (f, lam) in enumerate(combos):
        for k, delta in enumerate(sorted({p["delta"] for p in q})):
            pts = sorted([p for p in q if p["f"] == f and p["lam"] == lam and p["delta"] == delta], key=lambda p: p["beta"])
            ls, mk = STYLES[j % len(STYLES)]
            label = f"{'low' if f == f_lo else 'high'} start cost, {'imprecise' if lam == lam_lo else 'precise'} choices"
            ax.plot([p["beta"] for p in pts], [p["windows_for_se_beta_0.1"] for p in pts], ls=ls, marker=mk,
                    ms=4, lw=1.0, color=GRAYS[j], fillstyle="full" if k else "none", label=label if k else None)
    ax.axhline(6, color="0.4", lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_ylim(1, None)
    ax.text(0.95, 6 / 1.4, "one course: about 6 assignments", fontsize=7, color="0.3", ha="right", va="top")
    ax.set_xlabel("true present bias β (1 = none)")
    ax.set_ylabel("assignments needed\nto measure β to ±0.1")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig8_identification", root)


def fig9_reliability(res: dict, root) -> None:
    """Split-half reliability of EB parameter estimates: observed (real students) vs model-implied
    (the same students re-simulated from the fitted population), per module and parameter."""
    keys = [("EXP", "log_1m_delta", "EXP log(1−δ)"), ("QHN", "beta", "QHN β"), ("QHN", "log_1m_delta", "QHN log(1−δ)"),
            ("QHN", "log_f", "QHN log f"), ("QHN", "log_lam", "QHN log λ")]
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    for j, (m, k, lab) in enumerate(keys):
        o = [res["modules"][mod][m]["observed"][k]["split_half_r"] for mod in res["modules"]]
        s = [res["modules"][mod][m]["model_implied"][k]["split_half_r"] for mod in res["modules"]]
        ax.scatter(s, o, marker=STYLES[j][1], s=22, facecolors="none" if j % 2 else GRAYS[j], edgecolors=GRAYS[j], label=lab)
    ax.plot([0.2, 1], [0.2, 1], color="0.5", lw=0.7, ls=":")
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.text(0.95, 0.9, "observed = implied", fontsize=7, color="0.4", ha="right", rotation=40)
    ax.set_xlabel("model-implied split-half r (simulated students)")
    ax.set_ylabel("observed split-half r (real students)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig9_reliability", root)


def fig10_submission_aligned(res: dict, root) -> None:
    """Mean effort of on-time TMA submissions aligned on the submission day vs on the deadline."""
    a, d = res["aligned_on_submission"], res["aligned_on_deadline_same_pairs"]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.plot(a["days"], a["mean_effort"], color="0.0", marker="o", ms=3.5, lw=1.4, label="aligned on the hand-in day")
    ax.plot(d["days"], d["mean_effort"], color="0.45", ls="--", marker="s", ms=3.5, lw=1.2,
            label="same assignments, aligned on the deadline")
    ax.axvline(0, color="0.6", lw=0.7, ls=":")
    ax.set_xlabel("days relative to the submission day (solid) or the deadline (dashed)")
    ax.set_ylabel("mean daily effort level (0–3)")
    ax.text(0.45, 1.5, "aligned on the hand-in day", fontsize=8, color="0.0")
    ax.text(-7.2, 1.12, "same assignments,\naligned on the deadline", fontsize=8, color="0.35")
    save(fig, "fig10_submission_aligned", root)


def fig11_v3_timing(res: dict, root, stem: str = "fig11_v3_timing") -> None:
    """Timing of on-time submissions: observed vs simulated from the v3 (EXP) fitted populations, per module."""
    t = res["timing"]["EXP"]
    mods = sorted(t)
    bins = list(next(iter(t.values()))["observed"])
    labels = {"more_than_7_days_early": "> 7 days early", "4_7_days_early": "4–7", "1_3_days_early": "1–3",
              "on_deadline_day": "deadline day"}
    fig, axes = plt.subplots(1, len(mods), figsize=(1.45 * len(mods) + 1, 2.8), sharey=True)
    x = np.arange(len(bins))
    for ax, mod in zip(np.atleast_1d(axes), mods):
        ax.bar(x - 0.2, [t[mod]["observed"][b] for b in bins], width=0.4, color="0.25", label="observed")
        ax.bar(x + 0.2, [t[mod]["simulated"][b] for b in bins], width=0.4, color="0.75", edgecolor="black", lw=0.4,
               hatch="///", label="simulated")
        ax.set_title(f"{mod} (TV {t[mod]['tv']:.2f})", fontsize=8)
        ax.set_xticks(x, [labels[b] for b in bins], rotation=60, fontsize=6)
    np.atleast_1d(axes)[0].set_ylabel("share of on-time submissions")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=6)
    save(fig, stem, root)


def fig13_drift(res: dict, root) -> None:
    """Share of active days and rush ratio by the window's position in the student's sequence."""
    bp = res["by_position"]
    x = [r["pos"] for r in bp]
    fig, a1 = plt.subplots(figsize=(5.2, 3.0))
    a1.plot(x, [r["act"] for r in bp], color="0.1", marker="o", ms=3.5, label="share of active days (left)")
    a1.set_xlabel("position of the window in the student's sequence (0 = first, 1 = last)")
    a1.set_ylabel("share of active days")
    a2 = a1.twinx()
    a2.spines["right"].set_visible(True)
    a2.plot(x, [r["rush"] for r in bp], color="0.5", ls="--", marker="s", ms=3.5, label="rush ratio (right)")
    a2.set_ylabel("rush ratio (last-3-days share / uniform)")
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig13_drift", root)


def fig14_model_progression(res: dict, root) -> None:
    """Three model generations on three criteria (higher is better for the first, lower for the others)."""
    labels = ["v2\neffort", "v3\n+submit", "v3b\n+backgr."]
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9))
    x = np.arange(3)
    axes[0].bar(x, [1000 * (v - res["effort_ll_per_day_EXP"][0]) for v in res["effort_ll_per_day_EXP"]],
                color=["0.25", "0.55", "0.8"], edgecolor="black", lw=0.5)
    axes[0].set_ylabel("held-out effort log-lik.\nvs v2 (millinats/day)")
    axes[0].axhline(0, color="0.4", lw=0.6)
    axes[1].bar(x, res["timing_tv"], color=["0.25", "0.55", "0.8"], edgecolor="black", lw=0.5)
    axes[1].set_ylabel("submission timing: TV distance\n(simulated vs observed; lower = better)")
    lo = [100 * r[0] for r in res["never_worth_working_range"]]
    hi = [100 * r[1] for r in res["never_worth_working_range"]]
    axes[2].vlines(x, lo, hi, color="black", lw=3)
    axes[2].plot(x, lo, "_", color="black", ms=12)
    axes[2].plot(x, hi, "_", color="black", ms=12)
    axes[2].set_ylabel("population 'never worth working'\n(% of mass, module range)")
    axes[2].set_ylim(-3, 100)
    for ax in axes:
        ax.set_xticks(x, labels, fontsize=7)
        ax.set_xlim(-0.6, 2.6)
    fig.tight_layout()
    save(fig, "fig14_model_progression", root)


def fig15_exp4_v3b(res: dict, root) -> None:
    """SIMULATION. Interim deadlines for agents drawn from the joint-model populations: change in mean
    reward (three deadlines − one) per module, β-δ vs exponential agents; and by β (pooled β-δ agents)."""
    mods = sorted(res["modules"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.1))
    x = np.arange(len(mods))
    for k, (m, col, h) in enumerate((("QHN", "0.3", None), ("EXP", "0.75", "///"))):
        v = [100 * res["modules"][mod][m]["mean_benefit"] for mod in mods]
        a1.bar(x + (k - 0.5) * 0.38, v, width=0.38, color=col, edgecolor="black", lw=0.5, hatch=h,
               label="β-δ agents" if m == "QHN" else "exponential agents")
    a1.axhline(0, color="0.4", lw=0.6)
    a1.set_xticks(x, mods)
    a1.set_ylabel("Δ mean reward, 3 deadlines − 1\n(% of maximum, simulated)")
    a1.legend(frameon=False, fontsize=7)
    bb = [r for r in res["pooled_QHN"]["benefit_by_beta"] if r["len"] >= 50]
    a2.plot([r["b"] for r in bb], [100 * r["benefit"] for r in bb], color="black", marker="o", ms=4)
    a2.axhline(0, color="0.5", lw=0.6, ls=":")
    a2.set_xlabel("present bias β of the simulated agent")
    a2.set_ylabel("Δ mean reward (% of maximum)")
    fig.tight_layout()
    save(fig, "fig15_exp4_v3b", root)


def fig16_external(res: dict, root) -> None:
    """Randomized deadline experiment: observed effect of imposed deadlines (95 % CI) vs effects predicted by
    the exponential and β-δ populations fitted on NoDeadlines participants (two studies, two outcomes)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    outcomes = (("pages_completed", "pages completed"), ("late_days", "days of delay (sum over tasks)"))
    studies = [s for s in ("main", "supp") if s in res]
    for ax, (k, lab) in zip(axes, outcomes):
        for i, s in enumerate(studies):
            o = res[s]["observed_effects"][k]
            ax.errorbar([i], [o["diff"]], yerr=[[o["diff"] - o["ci95"][0]], [o["ci95"][1] - o["diff"]]], fmt="o",
                        color="black", ms=6, capsize=3, label="observed" if i == 0 else None)
            ax.plot([i + 0.18], [res[s]["predicted_effects"]["EXP"][k]], "s", color="0.6", mfc="none", ms=7,
                    label="exponential (predicted)" if i == 0 else None)
            ax.plot([i - 0.18], [res[s]["predicted_effects"]["QHN"][k]], "^", color="0.3", ms=7,
                    label="β-δ (predicted)" if i == 0 else None)
        ax.axhline(0, color="0.6", lw=0.6, ls=":")
        ax.set_xticks(range(len(studies)), ["Main (2025)" if s == "main" else "Supplemental (2024)" for s in studies])
        ax.set_xlim(-0.6, len(studies) - 0.4)
        ax.set_ylabel(f"Δ {lab}\n(imposed deadlines − none)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig16_external", root)
