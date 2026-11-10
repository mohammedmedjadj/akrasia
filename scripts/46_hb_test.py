"""Step 46: external test on the Hyndman & Bisin (2026) randomized deadline experiment (prereg A14).

1. Fit EXPc and QHN "HB agents" by empirical Bayes on the NoDeadlines participants of a study.
2. Recovery in this environment (run before the primary test is scored): synthetic NoDeadlines and
   Exogenous groups of the real sizes and environments, generated from each fitted population; both
   models refitted on the synthetic NoDeadlines group and scored on the synthetic Exogenous group.
3. Primary test: marginal likelihood of each real Exogenous participant's daily pages under each
   NoDeadlines-fitted population; QHN − EXPc, paired bootstrap over participants.
4. Effects: observed Exogenous − NoDeadlines differences vs differences predicted by simulating each
   fitted population under both schedules.
5. Descriptives: pages aligned on task submission (NoDeadlines); commitment demand (Endogenous).
Usage: python scripts/46_hb_test.py [main|supp]. Output: results/hb_<study>.json.
"""
import sys
import time

import numpy as np
import yaml
from scipy.special import logsumexp

from akrasia import hb
from akrasia.config import path
from akrasia.data import save_json
from akrasia.hierarchical import npmle

MODELS = ("EXP", "QHN")


def axis(v):
    if isinstance(v, dict):
        lo, hi, n = v["geom"]
        return np.geomspace(lo, hi, n)
    return np.asarray(v, dtype=float)


def grid(model, cfg):
    g = cfg["grids"][model]
    keys = ("disc", "delta", "c", "f", "lam")
    axes = [axis(g[k]) if k in g else np.array([1.0]) for k in keys]
    mesh = np.meshgrid(*axes, indexing="ij")
    return {k: m.ravel() for k, m in zip(keys, mesh)}


def env_groups(parts, r, deadlines=None):
    groups = {}
    for j, p in enumerate(parts):
        groups.setdefault(hb.env_of(p, r, deadlines), []).append(j)
    return groups


def ll_matrix(parts, model, grids, r):
    """[n_parts, n_θ] log-likelihoods; one policy table in memory at a time."""
    out = np.zeros((len(parts), grids[model]["lam"].size))
    for env, idx in env_groups(parts, r).items():
        out[idx] = hb.loglik([parts[j] for j in idx], hb.log_policy(model, grids[model], env))
    return out


def outcomes(pages, lengths, deadlines, days):
    """Per participant: pages completed, late days (sum over tasks), share of pages within the 3 days up to
    a deadline (days with τ_k ≤ τ ≤ τ_k + 2 for some task k)."""
    pages = np.asarray(pages)
    total = sum(lengths)
    cum_pages = np.minimum(np.cumsum(pages), total)
    done = cum_pages[-1]
    cum = np.cumsum(lengths)
    late = 0.0
    for k in range(3):
        reach = np.nonzero(cum_pages >= cum[k])[0]
        tau_done = days[reach[0]] if reach.size else days[-1] - 1        # never: counted to the end of the window
        late += max(0, deadlines[k] - tau_done)
    near = np.zeros(days.size, dtype=bool)
    for k in range(3):
        near |= (days >= deadlines[k]) & (days <= deadlines[k] + 2)
    share = pages[near].sum() / pages.sum() if pages.sum() > 0 else np.nan
    return done, late, share


def observed_outcomes(parts):
    return np.array([outcomes(p.pages, p.lengths, p.deadlines, hb.env_of(p, 1.0).days) for p in parts], dtype=float)


def simulated_outcomes(model, pi, grids, parts, r, rng, n_sims, deadlines=None):
    """Mean outcomes of agents drawn from pi, each placed in the environment of a real participant
    (optionally with other deadlines); one table per environment."""
    rows = np.zeros((len(parts), 3))
    for env, idx in env_groups(parts, r, deadlines).items():
        tab = hb.log_policy(model, grids[model], env)
        for j in idx:
            th = rng.choice(pi.size, size=n_sims, p=pi)
            pages = hb.simulate(tab[th], env, rng)
            p = parts[j]
            o = np.array([outcomes(x, p.lengths, env.deadlines, env.days) for x in pages], dtype=float)
            rows[j] = np.nanmean(o, axis=0)
        del tab
    return rows


def boot_diff(a, b, rng, n):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    d = [rng.choice(a, a.size).mean() - rng.choice(b, b.size).mean() for _ in range(n)]
    return {"diff": float(a.mean() - b.mean()), "ci95": np.percentile(d, [2.5, 97.5]).tolist()}


def recovery(gen, pi, grids, nod, exo, r, rng, R):
    """R synthetic experiments generated from (gen, pi): both models refitted on the synthetic NoDeadlines
    group and scored on the synthetic Exogenous group. Tables are computed once per environment."""
    plan = {}                                   # (group, rep) -> list of template participants
    for rep in range(R):
        plan[("nod", rep)] = list(rng.choice(np.array(nod, dtype=object), size=len(nod)))
        plan[("exo", rep)] = list(rng.choice(np.array(exo, dtype=object), size=len(exo)))
    envs = {}
    for key, tmpl in plan.items():
        for j, p in enumerate(tmpl):
            envs.setdefault(hb.env_of(p, r), []).append((key, j))
    ll = {(key, m): np.zeros((len(tmpl), grids[m]["lam"].size)) for key, tmpl in plan.items() for m in MODELS}
    for env, members in envs.items():
        tabs = {m: hb.log_policy(m, grids[m], env) for m in MODELS}
        th = rng.choice(pi.size, size=len(members), p=pi)
        pages = hb.simulate(tabs[gen][th], env, rng)
        for (key, j), x in zip(members, pages):
            p = plan[key][j]
            sp = hb.Participant(p.study, p.session, "syn", p.treatment, p.lengths, p.deadlines, p.tau_start, x,
                                (None, None, None), np.nan)
            for m in MODELS:
                ll[(key, m)][j] = hb.loglik([sp], tabs[m])[0]
        del tabs
    wins = []
    for rep in range(R):
        score = {}
        for m in MODELS:
            pi_m = npmle(ll[(("nod", rep), m)], n_iter=2000)[0]
            score[m] = float(logsumexp(ll[(("exo", rep), m)] + np.log(pi_m + 1e-300)[None], axis=1).sum())
        wins.append(max(score, key=score.get) == gen)
    return {"share_generating_model_wins": float(np.mean(wins)), "replications": R}


if __name__ == "__main__":
    t0 = time.time()
    study = sys.argv[1] if len(sys.argv) > 1 else "main"
    SUF = "_wide" if "wide" in sys.argv[1:] else ""          # A18.3: wide exponential grid
    cfg = yaml.safe_load(path(f"configs/hb{SUF}.yaml").read_text())
    rng = np.random.default_rng([cfg["seed"], 46, 0 if study == "main" else 1])
    parts = hb.load(study)
    r = hb.earnings_per_page(parts)
    nod = [p for p in parts if p.treatment == "NoDeadlines"]
    exo = [p for p in parts if p.treatment == "Exogenous"]
    endo = [p for p in parts if p.treatment == "Endogenous"]
    grids = {m: grid(m, cfg) for m in MODELS}
    out = {"study": study, "n": {"NoDeadlines": len(nod), "Exogenous": len(exo), "Endogenous": len(endo)},
           "earnings_per_page": r, "grid_sizes": {m: int(grids[m]["lam"].size) for m in MODELS}}

    # 1. fit on NoDeadlines
    pis, ll_nod = {}, {}
    for m in MODELS:
        ll_nod[m] = ll_matrix(nod, m, grids, r)
        pis[m] = npmle(ll_nod[m], n_iter=2000)[0]
        g = grids[m]
        out.setdefault("fit_NoDeadlines", {})[m] = {
            "marginal_ll": float(logsumexp(ll_nod[m] + np.log(pis[m] + 1e-300)[None], axis=1).sum()),
            "population_mean": {k: float(pis[m] @ g[k]) for k in ("disc", "delta", "c", "f", "lam")},
            "share_beta_lt_1": float(pis[m][g["disc"] < 0.999].sum()) if m == "QHN" else None}
    print("fit", out["fit_NoDeadlines"], f"{time.time() - t0:.0f}s", flush=True)

    # 2. recovery (before scoring the real Exogenous group)
    R, thr = cfg["recovery"]["replications"], cfg["recovery"]["threshold"]
    rec = {}
    for gen in MODELS:
        rec[gen] = recovery(gen, pis[gen], grids, nod, exo, r, rng, R)
        print("recovery", gen, rec[gen], f"{time.time() - t0:.0f}s", flush=True)
    out["recovery"] = rec
    out["recovery_passed"] = all(v["share_generating_model_wins"] >= thr for v in rec.values())
    save_json(out, f"results/hb_{study}{SUF}.json")

    # 3. primary test: out-of-sample prediction of the randomized Exogenous group
    marg = {}
    for m in MODELS:
        marg[m] = logsumexp(ll_matrix(exo, m, grids, r) + np.log(pis[m] + 1e-300)[None], axis=1)
    days = np.array([len(hb.observed_days(p)) for p in exo], dtype=float)
    d = marg["QHN"] - marg["EXP"]
    boot = [d[i].sum() / days[i].sum() for i in (rng.integers(0, d.size, d.size) for _ in range(cfg["bootstrap"]))]
    out["primary"] = {"exogenous_marginal_ll_per_day": {m: float(marg[m].sum() / days.sum()) for m in MODELS},
                      "QHN_minus_EXP_per_day": float(d.sum() / days.sum()),
                      "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                      "share_participants_QHN_better": float(np.mean(d > 0)),
                      "verdict": ("uninformative (recovery failed)" if not out["recovery_passed"] else
                                  "supported" if np.percentile(boot, 2.5) > 0 else "not supported")}
    print("primary", out["primary"], flush=True)

    # 4. effects: observed vs predicted (Exogenous − NoDeadlines)
    names = ("pages_completed", "late_days", "share_near_deadline")
    obs_n, obs_e = observed_outcomes(nod), observed_outcomes(exo)
    out["observed_effects"] = {k: boot_diff(obs_e[:, i], obs_n[:, i], rng, cfg["bootstrap"]) for i, k in enumerate(names)}
    out["observed_means"] = {"NoDeadlines": {k: float(np.nanmean(obs_n[:, i])) for i, k in enumerate(names)},
                             "Exogenous": {k: float(np.nanmean(obs_e[:, i])) for i, k in enumerate(names)}}
    pred = {}
    for m in MODELS:
        sim_n = simulated_outcomes(m, pis[m], grids, nod, r, rng, 200)
        sim_e = simulated_outcomes(m, pis[m], grids, exo, r, rng, 200)
        pred[m] = {k: float(np.nanmean(sim_e[:, i]) - np.nanmean(sim_n[:, i])) for i, k in enumerate(names)}
        pred[m]["levels"] = {"NoDeadlines": {k: float(np.nanmean(sim_n[:, i])) for i, k in enumerate(names)},
                             "Exogenous": {k: float(np.nanmean(sim_e[:, i])) for i, k in enumerate(names)}}
    out["predicted_effects"] = pred
    ob = out["observed_effects"]["pages_completed"]["diff"]
    out["secondary_QHN_closer_on_pages"] = bool(abs(pred["QHN"]["pages_completed"] - ob) < abs(pred["EXP"]["pages_completed"] - ob))

    # 5. descriptives
    rel = np.zeros(9)
    cnt = np.zeros(9)
    for p in nod:
        days_ = hb.env_of(p, r).days
        for k in range(3):
            if p.task_done_tau[k] is None:
                continue
            i0 = int(np.nonzero(days_ == p.task_done_tau[k])[0][0])
            for j, off in enumerate(range(-5, 4)):
                if 0 <= i0 + off < days_.size:
                    rel[j] += p.pages[i0 + off]
                    cnt[j] += 1
    end_al = np.zeros(9)
    for p in nod:
        days_ = hb.env_of(p, r).days
        i0 = int(np.nonzero(days_ == 0)[0][0])
        for j, off in enumerate(range(-5, 4)):
            end_al[j] += p.pages[i0 + off]
    out["aligned_on_task_submission_NoDeadlines"] = {"days": list(range(-5, 4)), "mean_pages": (rel / np.maximum(cnt, 1)).tolist()}
    out["aligned_on_end_NoDeadlines"] = {"days": list(range(-5, 4)), "mean_pages": (end_al / len(nod)).tolist()}
    out["endogenous_share_any_interim_deadline"] = float(np.mean([max(p.deadlines) > 0 for p in endo])) if endo else None
    out["endogenous_mean_deadlines_days_before_end"] = [float(np.mean([p.deadlines[k] for p in endo])) for k in range(3)] if endo else None
    out["seconds"] = round(time.time() - t0)
    save_json(out, f"results/hb_{study}{SUF}.json")
    print({k: out[k] for k in ("observed_effects", "predicted_effects", "secondary_QHN_closer_on_pages",
                               "endogenous_share_any_interim_deadline")})
