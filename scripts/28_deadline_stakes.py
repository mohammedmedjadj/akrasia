"""Step 28: deadline-day dip and assessment stakes — descriptive (prereg A8 points 4–5; the alignment on the submission day, a2, was NOT pre-registered).

(a) Deadline-day dip: mean effort level on the deadline day (τ = 0) and the day before (τ = 1), per
    module and by submission timing (submitted before the deadline day, on it, after it, never).
    Context: the current Open University policy sets the TMA cut-off at 12:00 noon UK time with a
    12-hour grace period (policy effective July 2025; the 2013–2014 rule is not verified), so the
    deadline day may be a half day. (a2) Effort of TMAs submitted on time, aligned on the submission
    day instead of the deadline.
(b) Stakes: per assessment window (module × presentation × assessment), mean daily effort level
    and rush ratio (share of window effort in the last 3 days / uniform share 3/H) over students;
    within-module Spearman correlation with the assessment weight (modules whose weights vary);
    rush in weight-0 assessments.
Output: results/deadline_stakes.json, results/stakes_windows.csv, figures/fig10_submission_aligned.{pdf,png}.
"""
import numpy as np
import polars as pl
from scipy import stats

from akrasia import plots
from akrasia.config import path
from akrasia.data import save_json

if __name__ == "__main__":
    t = pl.read_parquet(path("data/processed/trajectories.parquet"))
    t = t.with_columns(
        e0=pl.col("effort").list.get(-1), e1=pl.col("effort").list.get(-2),
        last3=pl.col("effort").list.tail(3).list.sum(),
        mean_level=pl.col("effort").list.mean(),
        timing=pl.when(~pl.col("submitted")).then(pl.lit("not submitted"))
        .when(pl.col("submission_rel_deadline") < 0).then(pl.lit("before deadline day"))
        .when(pl.col("submission_rel_deadline") == 0).then(pl.lit("on deadline day"))
        .otherwise(pl.lit("after deadline")))
    dip_mod = t.group_by("code_module").agg(pl.col("e0").mean(), pl.col("e1").mean(), pl.len()).sort("code_module")
    dip_time = t.group_by("timing").agg(pl.col("e0").mean(), pl.col("e1").mean(), pl.len()).sort("timing")
    dip_mod_time = (t.group_by("code_module", "timing").agg(pl.col("e0").mean(), pl.col("e1").mean(), pl.len())
                    .sort("code_module", "timing"))
    both = t.filter(pl.col("timing") != "before deadline day")       # τ = 1 and τ = 0 both pre-submission
    out = {"dip_pairs_not_submitted_early": {"e0": float(both["e0"].mean()), "e1": float(both["e1"].mean()),
                                             "n": both.height},
           "dip_by_module": dip_mod.to_dicts(), "dip_by_submission_timing": dip_time.to_dicts(),
           "dip_by_module_and_timing": dip_mod_time.to_dicts(),
           "share_submissions_by_timing": {r["timing"]: r["len"] / t.height for r in dip_time.to_dicts()}}
    # (a2) effort aligned on the submission day (submitted within the window, on time)
    sub = t.filter(pl.col("submitted") & (pl.col("submission_rel_deadline") <= 0)
                   & (-pl.col("submission_rel_deadline") <= pl.col("H") - 1))
    # TMAs only: a CMA is submitted through a quiz, whose clicks count as study effort (mechanical peak)
    sub = sub.filter(pl.col("assessment_type") == "TMA")
    acc, cnt = np.zeros(15), np.zeros(15)                    # days −7 … +7 around submission
    acc_d, cnt_d = np.zeros(15), np.zeros(15)                # same students, aligned on the deadline
    for e, r, h in zip(sub["effort"].to_list(), sub["submission_rel_deadline"].to_list(), sub["H"].to_list()):
        e = np.asarray(e, float)
        s_idx = h - 1 + r                                    # index of the submission day
        for k in range(-7, 8):
            if 0 <= s_idx + k < h:
                acc[k + 7] += e[s_idx + k]
                cnt[k + 7] += 1
            if 0 <= h - 1 + k < h:
                acc_d[k + 7] += e[h - 1 + k]
                cnt_d[k + 7] += 1
    out["aligned_on_submission"] = {"assessment_type": "TMA", "share_before_deadline_day": float((sub["submission_rel_deadline"] < 0).mean()), "days": list(range(-7, 8)), "mean_effort": (acc / np.maximum(cnt, 1)).tolist(),
                                    "n": cnt.tolist(), "n_pairs": sub.height,
                                    "argmax_day": int(np.argmax(acc / np.maximum(cnt, 1))) - 7}
    out["aligned_on_deadline_same_pairs"] = {"days": list(range(-7, 1)),
                                             "mean_effort": (acc_d[:8] / np.maximum(cnt_d[:8], 1)).tolist()}
    # (b) stakes, window level
    w = (t.with_columns(rush=pl.when(pl.col("total_effort") > 0)
                        .then(pl.col("last3") / pl.col("total_effort") / (3 / pl.col("H"))))
         .group_by("code_module", "code_presentation", "id_assessment")
         .agg(pl.col("weight").first(), pl.col("assessment_type").first(), pl.col("H").first(),
              pl.col("mean_level").mean(), pl.col("rush").mean().alias("rush_ratio"),
              (pl.col("total_effort") > 0).mean().alias("share_active"), pl.len().alias("n_students"))
         .sort("code_module", "code_presentation", "id_assessment"))
    per_mod = {}
    for mod in sorted(w["code_module"].unique().to_list()):
        g = w.filter(pl.col("code_module") == mod)
        res = {"n_windows": g.height, "weights": sorted(set(g["weight"].to_list()))}
        if g["weight"].n_unique() > 1:
            for col in ("mean_level", "rush_ratio", "share_active"):
                r = stats.spearmanr(g["weight"].to_numpy(), g[col].to_numpy())
                res[f"spearman_weight_{col}"] = {"rho": float(r.statistic), "p": float(r.pvalue)}
        per_mod[mod] = res
    # pooled within-module: ranks of weight and outcome within module
    wr = w.filter(pl.col("weight").n_unique().over("code_module") > 1).with_columns(
        rw=pl.col("weight").rank().over("code_module"), rl=pl.col("mean_level").rank().over("code_module"),
        rr=pl.col("rush_ratio").rank().over("code_module"))
    # partial rank correlation controlling for window length H (heavier assessments may have longer windows)
    wr = wr.with_columns(rh=pl.col("H").rank().over("code_module"))

    def partial(y):
        X = np.column_stack([np.ones(wr.height), wr["rh"].to_numpy()])
        res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
        return float(np.corrcoef(res(wr["rw"].to_numpy().astype(float)), res(wr[y].to_numpy().astype(float)))[0, 1])
    pooled = {"n_windows": wr.height,
              "partial_within_module_mean_level_given_H": partial("rl"),
              "partial_within_module_rush_ratio_given_H": partial("rr"),
              "spearman_within_module_weight_H": float(np.corrcoef(wr["rw"], wr["rh"])[0, 1]),
              "spearman_within_module_mean_level": float(np.corrcoef(wr["rw"], wr["rl"])[0, 1]),
              "spearman_within_module_rush_ratio": float(np.corrcoef(wr["rw"], wr["rr"])[0, 1])}
    within0 = {}
    for mod in ("BBB", "FFF"):
        g = w.filter(pl.col("code_module") == mod)
        within0[mod] = {k: {"n": h.height, "mean_level": float(h["mean_level"].mean()),
                            "rush_ratio": float(h["rush_ratio"].mean()), "share_active": float(h["share_active"].mean())}
                        for k, h in (("weight0", g.filter(pl.col("weight") == 0)), ("weighted", g.filter(pl.col("weight") > 0)))}
    zero = w.filter(pl.col("weight") == 0)
    pos = w.filter(pl.col("weight") > 0)
    out["stakes"] = {
        "per_module": per_mod, "pooled_within_module": pooled, "weight0_vs_weighted_within_module": within0,
        "weight0_windows": {"n": zero.height, "modules": sorted(set(zero["code_module"].to_list())),
                            "mean_rush_ratio": float(zero["rush_ratio"].mean()),
                            "share_windows_rush_ratio_gt_1": float((zero["rush_ratio"] > 1).mean()),
                            "mean_level": float(zero["mean_level"].mean())},
        "weighted_windows": {"n": pos.height, "mean_rush_ratio": float(pos["rush_ratio"].mean()),
                             "share_windows_rush_ratio_gt_1": float((pos["rush_ratio"] > 1).mean()),
                             "mean_level": float(pos["mean_level"].mean())},
    }
    w.write_csv(path("results/stakes_windows.csv"))
    save_json(out, "results/deadline_stakes.json")
    plots.fig10_submission_aligned(out, path("figures"))
    print(dip_mod, dip_time, sep="\n")
    print(out["aligned_on_submission"], out["aligned_on_deadline_same_pairs"], within0, sep="\n")
    print(pooled, out["stakes"]["weight0_windows"], out["stakes"]["weighted_windows"], sep="\n")
