"""Zhang & Ma (2024) external validation (CLAUDE.md §3.2, §7).

Day 1 part: parse the OSF data and reproduce the paper's main-analysis sample (n = 84), following
their notebook `final_paper_script.ipynb`:
  1. start from `FollowUpStudymatrixDf_finalpaper_loose7Credit.csv` (93 students who completed the
     7-hour requirement and did not continue beyond it);
  2. exclusions (pre-registered by the authors): failed ≥ 2 attention checks, or always chose the same
     option in the intertemporal task. Excluded students have a missing `DiscountRate_lnk`, so the
     final sample is the rows with a non-missing `DiscountRate_lnk` (their cell 59).
  3. MUCD (their cell 29): the last non-zero daily credit is reduced by (Total credits − 7) so that
     every student totals exactly 7 h; MUCD = Σ_day day · credit_day / 7, day = index in the
     `delta progress` list.
The model-fitting part of the validation is added on Day 4.

Strings in the CSV are Python literals; they are parsed with `ast.literal_eval` (numbers only) or a
regex (dates). `eval` is never used.
"""
from __future__ import annotations

import ast
import re
from datetime import date

import numpy as np
import polars as pl
from scipy import stats

from akrasia.config import path

ZM_DIR = "data/raw/zhang_ma"
FILE_7CREDIT = "FollowUpStudymatrixDf_finalpaper_loose7Credit.csv"
FILE_ALL = "FollowUpStudymatrixDf_finalpaper.csv"
UNIT_HOURS = 0.5
REQUIRED_HOURS = 7.0

_DATE_RE = re.compile(r"datetime\.date\((\d{4}),\s*(\d{1,2}),\s*(\d{1,2})\)")


def parse_number_list(s: str) -> list[float]:
    val = ast.literal_eval(s)
    if not isinstance(val, list) or not all(isinstance(x, (int, float)) for x in val):
        raise ValueError("expected a list of numbers")
    return [float(x) for x in val]


def parse_date_list(s: str) -> list[date]:
    return [date(int(y), int(m), int(d)) for y, m, d in _DATE_RE.findall(s)]


def mucd_from_delta(delta: list[float], total_credits: float) -> tuple[float, list[float]]:
    """Mean Unit Completion Day, exactly as in the authors' notebook (cell 29)."""
    d = list(delta)
    nz = [i for i, e in enumerate(d) if e > 0]
    d[nz[-1]] = d[nz[-1]] - (total_credits - REQUIRED_HOURS)
    return sum(v * i for i, v in enumerate(d)) / REQUIRED_HOURS, d


def load_raw(file: str = FILE_7CREDIT) -> pl.DataFrame:
    return pl.read_csv(path(ZM_DIR) / file, infer_schema_length=0)


def reproduce_sample() -> tuple[pl.DataFrame, dict]:
    """Return the n = 84 analysis sample with parsed trajectories, and a report dict."""
    raw = load_raw()
    report: dict = {"n_loose7credit_file": raw.height}
    flag_att = raw["InterTemporalTask_failattentioncheckmorethanonce"].is_not_null()
    flag_one = raw["InterTemporalTask_alwayschoose1or2"].is_not_null()
    report["n_excluded_attention"] = int(flag_att.sum())
    report["n_excluded_always_same_option"] = int(flag_one.sum())
    report["n_excluded_union"] = int((flag_att | flag_one).sum())
    lnk_missing = raw["DiscountRate_lnk"].is_null()
    report["n_missing_lnk"] = int(lnk_missing.sum())
    report["exclusion_flags_match_missing_lnk"] = bool(((flag_att | flag_one) == lnk_missing).all())

    rows = []
    for r in raw.filter(~lnk_missing).iter_rows(named=True):
        total = float(r["Total credits"])
        delta = parse_number_list(r["delta progress"])
        cum = parse_number_list(r["cumulative progress"])
        mucd, delta7 = mucd_from_delta(delta, total)
        units = np.rint(np.asarray(delta7) / UNIT_HOURS).astype(int)
        rows.append({
            "sub_index_194": int(r["SUB_INDEX_194"]),
            "sub_index_93": int(r["SUB_INDEX_SUBSET_93"]),
            "lnk_lab": float(r["DiscountRate_lnk"]),
            "total_credits": total,
            "mucd": mucd,
            "task_completion_day": next(i for i, v in enumerate(cum) if v >= REQUIRED_HOURS),
            "n_sessions": len(parse_number_list(r["credit list KeepSameDate"])),
            "first_session": min(parse_date_list(r["date list KeepSameDate"])).isoformat(),
            "n_days": len(delta),
            "units_per_day": units.tolist(),
            "action_per_day": np.minimum(units, 3).tolist(),  # action 0, 1, 2, 3+ (§7)
            "max_units_one_day": int(units.max()),
            "acad_proc_freq_mean": float(r["AcadeProcFreq_mean"]) if r["AcadeProcFreq_mean"] else None,
            "age_year": float(r["age_year"]) if r["age_year"] else None,
            "gender": r["gender"],
        })
    sample = pl.DataFrame(rows)
    report["n_final"] = sample.height
    report["n_days_per_student"] = sorted(set(sample["n_days"].to_list()))
    report["units_total_per_student"] = sorted(set(int(sum(u)) for u in sample["units_per_day"].to_list()))
    report["share_students_with_day_over_3_units"] = float((sample["max_units_one_day"] > 3).mean())
    m = sample["mucd"].to_numpy()
    lnk = sample["lnk_lab"].to_numpy()
    r_p, p_p = stats.pearsonr(lnk, m)
    rho, p_s = stats.spearmanr(lnk, m)
    report["mucd_mean"] = float(m.mean())
    report["mucd_sd_ddof0"] = float(m.std())
    report["mucd_min"] = float(m.min())
    report["mucd_max"] = float(m.max())
    report["task_completion_day_mean"] = float(sample["task_completion_day"].mean())
    report["lnk_min"] = float(lnk.min())
    report["lnk_max"] = float(lnk.max())
    report["pearson_r_lnk_mucd"] = float(r_p)
    report["pearson_p_lnk_mucd"] = float(p_p)
    report["spearman_rho_lnk_mucd"] = float(rho)
    report["spearman_p_lnk_mucd"] = float(p_s)
    report["paper_reported"] = {"n": 84, "r_lnk_mucd": 0.28, "mucd_mean": 49.6,
                                "source": "Zhang & Ma (2024), Sci Rep 14:14642; authors' notebook outputs"}
    return sample, report


# ---------------------------------------------------------------------------------------------
# Day 4: fitting the four agents to the Zhang & Ma trajectories (§7, prereg HV1–HV3, A1, A2)
# ---------------------------------------------------------------------------------------------
N_UNITS_REQUIRED = 14


def _zm_env(T: int):
    from akrasia.agents import reward_step
    return reward_step(np.arange(N_UNITS_REQUIRED + 1), N_UNITS_REQUIRED)


def _eb_columns(ll: np.ndarray, gr: dict, model: str, cfg: dict) -> dict:
    from akrasia.hierarchical import npmle, posterior
    from akrasia.policy_tables import param_name
    from akrasia.recovery import transform

    pi, _ = npmle(ll)
    post = posterior(ll, pi)
    kind = cfg["grid"][param_name(model, "disc")]["kind"]
    return {"eb_disc": post @ gr["disc"], "eb_disc_tr": post @ transform(gr["disc"], kind),
            "eb_f": post @ gr["f"], "eb_delta": post @ gr["delta"], "eb_log_lam": post @ np.log(gr["lam"])}


def fit_zm(sample: pl.DataFrame, cfg: dict) -> pl.DataFrame:
    """Grid MLE and empirical Bayes (v2 primary) of the four agents for each Zhang & Ma student.

    Environment: T = number of daily entries (110), E ∈ {0 … 14} units, reward R(E) = 1[E ≥ 14] on
    the last day, actions = units that day in categories 0, 1, 2, 3+ (likelihood uses the category,
    the state advances by the true number of units). Days after the 14th unit are dropped. No
    weekday bias (Zhang & Ma's sessions are scheduled lab slots).
    """
    from akrasia.agents import MODELS
    from akrasia.fit import count_matrix, grid_mle, loglik
    from akrasia.policy_tables import table

    T = int(sample["n_days"].max())
    R = _zm_env(T)
    seqs = sample["units_per_day"].to_list()
    N = count_matrix(np.arange(len(seqs)), seqs, len(seqs), T, N_UNITS_REQUIRED, stop_at=N_UNITS_REQUIRED)
    days = np.asarray(N.sum(1)).ravel()
    rows = []
    for m in MODELS:
        tab, gr = table(m, None, cfg, R=R, T=T)
        ll = loglik(N, tab)
        del tab
        best, llb = grid_mle(ll)
        rows.append(sample.select("sub_index_194", "lnk_lab", "mucd").with_columns(
            model=pl.lit(m), disc=gr["disc"][best], f=gr["f"][best], lam=gr["lam"][best], delta=gr["delta"][best],
            ll=llb, n_days_fitted=days, **_eb_columns(ll, gr, m, cfg)))
    return pl.concat(rows)


def zm_recovery(cfg: dict, n_agents: int = 84, n_reps: int = 5, seed: int = 0, T: int = 110) -> dict:
    """Parameter recovery in the Zhang & Ma environment (prereg A5, point 3): agents drawn uniformly
    from the grid interior, one 110-day trajectory each, refit by grid MLE and EB (population
    distribution estimated on the n_agents simulated students, as for the real n = 84)."""
    from akrasia.agents import MODELS, log_policy, simulate
    from akrasia.fit import count_matrix, grid_mle, loglik
    from akrasia.policy_tables import param_name, table
    from akrasia.recovery import sample_interior, transform

    rng = np.random.default_rng(seed)
    R = _zm_env(T)
    out = {}
    for m in MODELS:
        tab, gr = table(m, None, cfg, R=R, T=T)
        kind = cfg["grid"][param_name(m, "disc")]["kind"]
        r_mle, r_eb, done_share = [], [], []
        for _ in range(n_reps):
            th = sample_interior(m, cfg, n_agents, rng)
            lp = log_policy(m, th["disc"], th["c"], th["lam"], R, T, f=th["f"], delta=th["delta"])
            acts = simulate(lp, np.full(n_agents, T), rng)
            seqs = [a.tolist() for a in acts]
            done_share.append(float(np.mean([sum(x) >= N_UNITS_REQUIRED for x in seqs])))
            N = count_matrix(np.arange(n_agents), seqs, n_agents, T, N_UNITS_REQUIRED, stop_at=N_UNITS_REQUIRED)
            ll = loglik(N, tab)
            best, _ = grid_mle(ll)
            eb = _eb_columns(ll, gr, m, cfg)
            t = transform(th["disc"], kind)
            r_mle.append(float(np.corrcoef(t, transform(gr["disc"][best], kind))[0, 1]))
            r_eb.append(float(np.corrcoef(t, eb["eb_disc_tr"])[0, 1]))
        out[m] = {"pearson_r_disc_mle_mean": float(np.nanmean(r_mle)), "pearson_r_disc_eb_mean": float(np.nanmean(r_eb)),
                  "reps_mle": r_mle, "reps_eb": r_eb, "share_simulated_completing_14_units": float(np.mean(done_share))}
        del tab
    return out


def spearman_boot(x: np.ndarray, y: np.ndarray, alternative: str, n_boot: int, rng) -> dict:
    res = stats.spearmanr(x, y, alternative=alternative)
    n = x.size
    boots = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        boots[b] = stats.spearmanr(x[i], y[i]).statistic
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"n": int(n), "rho": float(res.statistic), "p_value": float(res.pvalue),
            "alternative": alternative, "ci95": [float(lo), float(hi)]}
