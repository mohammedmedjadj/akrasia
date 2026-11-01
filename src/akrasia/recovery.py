"""Parameter recovery and model recovery (CLAUDE.md §6.5)."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from akrasia.agents import MODELS, log_policy, reward_saturating, simulate
from akrasia.fit import count_matrix, grid_mle, loglik
from akrasia.policy_tables import PARAMS, _axis, param_name


def transform(v: np.ndarray, kind: str) -> np.ndarray:
    """Scale on which a parameter is sampled and correlated."""
    v = np.asarray(v, dtype=np.float64)
    if kind == "geom":
        return np.log(np.maximum(v, 1e-5))
    if kind == "one_minus_geom":
        return np.log(np.maximum(1.0 - v, 1e-6))
    return v


SCALE_LABEL = {"geom": "log", "one_minus_geom": "log(1-delta)", "lin": "raw"}


def sample_interior(model: str, cfg: dict, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Continuous θ drawn uniformly (on the sampling scale) between the 2nd and 2nd-to-last
    non-boundary grid values."""
    out = {}
    for key in PARAMS:
        ax = _axis(model, key, cfg)
        if ax.size == 1:                       # fixed parameter
            out[key] = np.full(n, ax[0])
            continue
        spec = cfg["grid"][param_name(model, key)]
        if spec["kind"] == "one_minus_geom":
            ax = ax[ax < 1.0]
            out[key] = 1.0 - np.exp(rng.uniform(np.log(1 - ax[-2]), np.log(1 - ax[1]), n))
        elif spec["kind"] == "geom":
            ax = ax[ax > 0]
            out[key] = np.exp(rng.uniform(np.log(ax[1]), np.log(ax[-2]), n))
        else:
            out[key] = rng.uniform(ax[1], ax[-2], n)
    return out


def simulate_agents(model: str, theta: dict, kappa: float, H_pool: np.ndarray, n_windows: int,
                    cfg: dict, rng: np.random.Generator, bias=None) -> list[list[list[int]]]:
    """Simulated effort sequences: [agent][window] -> chronological list of actions."""
    R = reward_saturating(np.arange(cfg["e_max"] + 1), kappa)
    n = theta["disc"].size
    lp = log_policy(model, theta["disc"], theta["c"], theta["lam"], R, cfg["t_max"], f=theta["f"],
                    delta=theta.get("delta", 1.0), bias=bias)
    out = [[None] * n_windows for _ in range(n)]
    for w in range(n_windows):
        H = rng.choice(H_pool, size=n)
        acts = simulate(lp, H, rng)
        for i in range(n):
            out[i][w] = acts[i, : H[i]].tolist()
    return out


def counts_for(seqs_by_agent, windows, cfg):
    ids, seqs = [], []
    for i, ws in enumerate(seqs_by_agent):
        for w in windows:
            ids.append(i)
            seqs.append(ws[w])
    return count_matrix(np.array(ids), seqs, len(seqs_by_agent), cfg["t_max"], cfg["e_max"])


def in_region(c, lam, f, reg: dict) -> np.ndarray:
    c, lam, f = map(np.asarray, (c, lam, f))
    ok = (lam >= reg["lam_min"]) & (c >= reg.get("c_min", -np.inf)) & (c <= reg.get("c_max", np.inf))
    ok &= (f >= reg.get("f_min", -np.inf)) & (f <= reg.get("f_max", np.inf))
    return ok


def parameter_recovery(model: str, tab: np.ndarray, gr: dict, kappa: float, H_pool, cfg: dict,
                       n_agents: int, n_windows: int, rng, bias=None) -> dict:
    """Simulate agents, refit by grid MLE and by empirical Bayes (posterior means on the sampling
    scale, population distribution estimated by EM on the simulated population)."""
    from akrasia.hierarchical import npmle, posterior

    theta = sample_interior(model, cfg, n_agents, rng)
    seqs = simulate_agents(model, theta, kappa, H_pool, n_windows, cfg, rng, bias=bias)
    N = counts_for(seqs, range(n_windows), cfg)
    ll = loglik(N, tab)
    best, _ = grid_mle(ll)
    pi, _ = npmle(ll)
    post = posterior(ll, pi)
    res = {"model": model, "n_agents": n_agents, "n_windows": n_windows, "params": {}}
    for key in PARAMS:
        name = param_name(model, key)
        t, r = theta[key], gr[key][best]
        if np.ptp(t) == 0:                     # fixed parameter: nothing to recover
            continue
        kind = cfg["grid"][name]["kind"]
        eb = post @ transform(gr[key], kind)
        res["params"][name] = {
            "pearson_r_sampling_scale": float(np.corrcoef(transform(t, kind), transform(r, kind))[0, 1]),
            "spearman_rho": float(spearmanr(t, r).statistic),
            "pearson_r_eb_posterior_mean": float(np.corrcoef(transform(t, kind), eb)[0, 1]),
            "scale": SCALE_LABEL[kind],
        }
    res["true"] = {k: theta[k].tolist() for k in PARAMS}
    res["recovered"] = {k: gr[k][best].tolist() for k in PARAMS}
    res["eb_post_mean_disc_sampling_scale"] = (post @ transform(gr["disc"], cfg["grid"][param_name(model, "disc")]["kind"])).tolist()
    return res


def model_recovery(tables: dict, kappa: float, H_pool, cfg: dict, n_agents: int, n_windows: int, rng,
                   bias=None) -> dict:
    """Simulate from each model, fit all four on odd windows, pick the winner by held-out LL
    (grid MLE) and by empirical-Bayes posterior predictive held-out LL (v2 primary)."""
    from akrasia.hierarchical import npmle, posterior_predictive_ll
    fit_w = list(range(0, n_windows, 2))
    test_w = list(range(1, n_windows, 2))
    k = len(MODELS)
    confusion = np.zeros((k, k), dtype=int)
    confusion_in = np.zeros_like(confusion)
    confusion_eb = np.zeros_like(confusion)
    pop = {}                                       # population-level comparison (sum over agents)
    reg = cfg.get("identifiable_region")
    for i, gen in enumerate(MODELS):
        theta = sample_interior(gen, cfg, n_agents, rng)
        seqs = simulate_agents(gen, theta, kappa, H_pool, n_windows, cfg, rng, bias=bias)
        Nf, Nt = counts_for(seqs, fit_w, cfg), counts_for(seqs, test_w, cfg)
        test_ll = np.empty((n_agents, k))
        test_eb = np.empty((n_agents, k))
        for j, m in enumerate(MODELS):
            llf, llt = loglik(Nf, tables[m]), loglik(Nt, tables[m])
            best, _ = grid_mle(llf)
            test_ll[:, j] = llt[np.arange(n_agents), best]
            pi, _ = npmle(llf)
            test_eb[:, j] = posterior_predictive_ll(llf, llt, pi)
        winners = test_ll.argmax(axis=1)
        confusion[i] = np.bincount(winners, minlength=k)
        confusion_eb[i] = np.bincount(test_eb.argmax(axis=1), minlength=k)
        # population level: total held-out LL per fitted model; bootstrap over agents
        tot = test_eb.sum(0)
        boot = np.array([test_eb[rng.integers(0, n_agents, n_agents)].sum(0).argmax() for _ in range(1000)])
        pop[gen] = {"winner_eb_total": MODELS[int(tot.argmax())],
                    "eb_total_ll_per_day": dict(zip(MODELS, (tot / Nt.sum()).tolist())),
                    "bootstrap_share_correct_winner": float(np.mean(boot == i)),
                    "winner_mle_total": MODELS[int(test_ll.sum(0).argmax())]}
        if reg:
            inside = in_region(theta["c"], theta["lam"], theta["f"], reg)
            confusion_in[i] = np.bincount(winners[inside], minlength=k)
    return {"models": list(MODELS), "rows_generating_cols_winning": confusion.tolist(),
            "n_agents_per_model": n_agents, "n_windows": n_windows, "fit_windows": fit_w,
            "test_windows": test_w,
            "share_correct": (np.trace(confusion) / confusion.sum()).item(),
            "eb": {"rows_generating_cols_winning": confusion_eb.tolist(),
                   "share_correct": (np.trace(confusion_eb) / confusion_eb.sum()).item()},
            "population_level": pop,
            "inside_region_true_params": {
                "rows_generating_cols_winning": confusion_in.tolist(),
                "share_correct": (np.trace(confusion_in) / max(confusion_in.sum(), 1)).item()}}
