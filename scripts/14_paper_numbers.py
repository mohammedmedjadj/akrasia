"""Step 14: export every number used in the paper as LaTeX macros (paper/numbers.tex).

The paper never contains a typed result (CLAUDE.md §1.1): it uses \\macro{} values generated here
from results/*.json|csv (model v2) and results/v1/ (first version, appendix). A missing input gives
a visible "??" (and makes tests/test_paper_macros.py fail).
"""
import json
import re

import numpy as np
import polars as pl

from akrasia.config import path

MACROS: dict[str, str] = {}
MODELS = ("EXP", "HYP", "QHN", "QHS")


def load(name):
    p = path(f"results/{name}")
    return json.loads(p.read_text()) if p.exists() else None


def put(name: str, value, fmt: str = "{:.2f}"):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"macro names must be letters only: {name}")
    if value is None or (isinstance(value, float) and np.isnan(value)):
        MACROS[name] = "??"
    elif isinstance(value, str):
        MACROS[name] = value
    else:
        MACROS[name] = fmt.format(value)


def intc(v):
    return f"{int(v):,}".replace(",", "{,}")


def pct(v, d=0):
    return f"{100 * v:.{d}f}\\,\\%"


def milli(v, d=1):
    """nats/day × 10^3 with sign."""
    return f"{1000 * v:+.{d}f}"


def ci_milli(ci, d=1):
    return f"[{1000 * ci[0]:+.{d}f}, {1000 * ci[1]:+.{d}f}]"


if __name__ == "__main__":
    # ---------------- data and Experiment 1 ----------------
    dc, tc = load("data_counts.json"), load("trajectory_counts.json")
    put("nRegistrations", intc(dc["registrations_student_presentation"]))
    put("nUniqueStudents", intc(dc["unique_students"]))
    put("nVleRows", intc(dc["tables"]["studentVle"]["rows"]))
    for k, m in [("windows_after_h_min", "nWindows"), ("pairs_final", "nPairs"),
                 ("student_presentations_final", "nUnits"), ("pairs_all_registrations_x_windows", "nPairsAll"),
                 ("pairs_registered_until_deadline", "nPairsRegistered"), ("pairs_not_banked", "nPairsNotBanked")]:
        put(m, intc(tc[k]))
    put("shareZeroDays", pct(tc["share_zero_days"]))
    s = pl.read_csv(path("results/exp1_last3_share.csv"))
    allr = s.filter(pl.col("code_module") == "ALL").row(0, named=True)
    put("lastThreeShare", pct(allr["share_effort_ratio_of_sums"], 1))
    put("lastThreeUniform", pct(allr["uniform_baseline"], 1))
    put("lastThreeShareMax", pct(s.filter(pl.col("code_module") != "ALL")["share_effort_ratio_of_sums"].max(), 1))
    put("lastThreeShareMin", pct(s.filter(pl.col("code_module") != "ALL")["share_effort_ratio_of_sums"].min(), 1))
    cl = load("exp1_clusters.json")
    put("kClusters", str(cl["k_chosen"]))
    put("silhouetteK", f"{cl['silhouette_by_k'][str(cl['k_chosen'])]:.2f}")
    put("shareSteady", pct(cl["cluster_share"][0]))
    put("shareLateRush", pct(cl["cluster_share"][1]))
    st = load("exp1_submission_timing.json")
    put("subBefore", pct(st["share_submitted_before_deadline_day"]))
    put("subOnDay", pct(st["share_submitted_on_deadline_day"]))
    put("subLate", pct(st["share_submitted_late"]))
    put("subNone", pct(st["share_not_submitted"]))
    rt = load("resource_types_summary.json")
    put("quizRatio", rt["ratio_near_over_far"]["quiz"])
    put("forumRatio", rt["ratio_near_over_far"]["forumng"])
    wb = load("weekday_bias.json")
    put("weekdayAmp", max(max(abs(x) for x in v) for v in wb.values()))

    # ---------------- recovery (v2) ----------------
    rp, rm = load("recovery_params.json"), load("recovery_models.json")
    for m in MODELS:
        p = rp["models"][m]["params"]
        disc = next(k for k in p if k not in ("f", "lam", "qh_delta"))
        put(f"recEB{m}", p[disc]["pearson_r_eb_posterior_mean"])
        put(f"recMLE{m}", p[disc]["pearson_r_sampling_scale"])
        put(f"recF{m}", p["f"]["pearson_r_eb_posterior_mean"])
        put(f"recLam{m}", p["lam"]["pearson_r_eb_posterior_mean"])
    put("recDeltaQHN", rp["models"]["QHN"]["params"]["qh_delta"]["pearson_r_eb_posterior_mean"])
    put("modelRecMLE", pct(rm["share_correct"]))
    put("modelRecEB", pct(rm["eb"]["share_correct"]))
    for g in MODELS:
        put(f"popRec{g}", pct(rm["population_level"][g]["bootstrap_share_correct_winner"]))
    put("popRecEXPwinner", rm["population_level"]["EXP"]["winner_eb_total"])
    pr = load("population_recovery.json")
    for mod in ("DDD", "BBB"):
        q = pr["modules"][mod]["QHN_population_recovery"]
        put(f"prTrue{mod}", pct(q["generating_sample"]["share_beta_lt_1"]))
        put(f"prRec{mod}", pct(q["recovered"]["share_beta_lt_1"]))
        put(f"prWin{mod}", pr["modules"][mod]["QHN_generated_model_comparison"]["winner"])
    zr = load("zm_recovery.json")
    for m in MODELS:
        put(f"zmRec{m}", zr["models"][m]["pearson_r_disc_eb_mean"])
    ur = load("recovery_urg.json")
    put("recU", ur["parameter_recovery"]["params"]["u"]["pearson_r_eb_posterior_mean"])
    put("urgPopRec", pct(ur["population_comparison"]["URG"]["bootstrap_share_URG_wins"]))
    gref = load("grid_refinement.json")
    if gref:
        for m, v in gref["models"].items():
            put(f"gridGain{m}", v["median_gain_per_day"], "{:.4f}")
            put(f"gridGainP{m}", v["p90_gain_per_day"], "{:.4f}")

    # ---------------- Experiment 2 (v2, population level) ----------------
    e2 = load("exp2_summary.json")
    pop, t = e2["heldout_ll_per_day_population"], e2["tests"]
    for k in list(MODELS) + ["URG", "BASE", "BASE_EB"]:
        if k in pop:
            put("pop" + k.replace("_", ""), pop[k], "{:.4f}")
    for m in MODELS:
        put(f"popMLE{m}", pop[f"{m}_mle"], "{:.4f}")
    put("nCompared", intc(e2["n_units_compared"]))
    put("bestPop", e2["best_agent_population"])
    put("HfiveDiff", milli(t["H5_QHN_minus_EXP"]["diff_ll_per_day"], 2))
    put("HfiveCI", ci_milli(t["H5_QHN_minus_EXP"]["ci95"], 2))
    put("HfiveVerdict", e2["verdicts"]["H5"])
    put("HsixVerdict", e2["verdicts"]["H6"])
    put("HsevenVerdict", e2["verdicts"]["H7"])
    put("HsixDiffEXP", milli(t["H6_weekday_bias"]["EXP"]["diff_ll_per_day"]))
    put("HsixDiffQHN", milli(t["H6_weekday_bias"]["QHN"]["diff_ll_per_day"]))
    put("HsevenDiff", milli(t["H7_free_delta"]["QHN"]["diff_ll_per_day"]))
    put("HsevenCI", ci_milli(t["H7_free_delta"]["QHN"]["ci95"]))
    put("hypDiff", milli(t["HYP_minus_EXP"]["diff_ll_per_day"]))
    b = t["best_agent_minus_pooled_baseline"]
    put("bestVsBase", milli(b["diff_ll_per_day"]))
    put("bestVsBaseShare", pct(b["share_students_a_better"]))
    u = t["A6_URG_minus_best_discounting"]
    put("urgDiff", milli(u["diff_ll_per_day"]))
    put("urgCI", ci_milli(u["ci95"]))
    sh = e2["H2_v2_per_student_shares"]["share"]
    for m in MODELS:
        put(f"win{m}", pct(sh[m]))
    bm = pl.read_csv(path("results/exp2_by_module.csv"))
    put("modsBaseBeaten", str(int((bm.select(list(MODELS)).max_horizontal() > bm["BASE_EB"]).sum())))
    pp = pl.read_csv(path("results/exp2_population_params.csv")).filter(pl.col("model") == "QHN")
    put("shareBetaMin", pct(pp["share_beta_lt_1"].min()))
    put("shareBetaMax", pct(pp["share_beta_lt_1"].max()))
    put("medianDeltaMin", pp["median_delta"].min())
    put("medianDeltaMax", pp["median_delta"].max())
    put("nModsMedianBetaOne", str(int((pp["median_beta"] >= 0.999).sum())))
    fits = pl.read_parquet(path("results/fits.parquet"))
    put("medianEbDeltaEXP", float(fits.filter(pl.col("model") == "EXP")["eb_disc"].median()))
    put("medianEbF", float(fits.filter(pl.col("model") == "EXP")["eb_f"].median()))
    ppc = load("ppc_summary.json")
    if ppc:
        for m, v in ppc["models"].items():
            put(f"ppcRmse{m}", v["rmse_weighted"], "{:.3f}")
            put(f"ppcLast{m}", v["mean_pred_last3"])
        put("ppcLastObs", next(iter(ppc["models"].values()))["mean_obs_last3"])

    # ---------------- Experiment 3 ----------------
    e3 = load("exp3_summary.json")
    r = e3["results"]
    put("expThreeModel", e3["model_for_parameters"])
    put("expThreeN", intc(e3["n_units"]))
    put("expThreePos", pct(e3["positive_rate"]))
    for k, m in [("params_logistic", "aucParams"), ("raw_lightgbm", "aucRaw"), ("both_lightgbm", "aucBoth"),
                 ("params_mle_logistic", "aucParamsMLE")]:
        put(m, r[k]["auc_mean"], "{:.3f}")
        put(m + "SD", r[k]["auc_sd"], "{:.3f}")
    put("aucRatio", pct(e3["headline_ratio_auc_params_over_blackbox"]))
    put("aucRatioChance", pct(e3["headline_ratio_above_chance"]))

    # ---------------- validation ----------------
    zs, zv = load("zm_sample.json"), load("zm_validation.json")
    put("zmN", str(zs["n_final"]))
    put("zmR", zs["pearson_r_lnk_mucd"], "{:.3f}")
    put("zmMucd", zs["mucd_mean"], "{:.1f}")
    for k, m in [("HV1_QHN_beta_vs_lnk", "HVone"), ("HV2_HYP_logk_vs_lnk", "HVtwo"),
                 ("HV3a_QHN_beta_vs_MUCD", "HVthreeA"), ("HV3b_HYP_logk_vs_MUCD", "HVthreeB")]:
        put(f"{m}rho", zv[k].get("rho"))

    # ---------------- Experiment 4 ----------------
    e4 = load("exp4_summary.json")
    a = e4["population_best_model_agents"]
    for s_, w in (("S0", "zero"), ("S1", "one"), ("S2", "two")):
        put(f"compS{w}", pct(a[f"{s_}_completion"], 1))
    for key, mac in (("H4a_QHN_beta_lt_1", "HfourA"), ("H4b_EXP", "HfourB")):
        h = e4[key]
        put(mac + "one", 100 * h["benefit_S1"], "{:+.1f}")
        put(mac + "two", 100 * h["benefit_S2"], "{:+.1f}")
        put(mac + "verdict", h["verdict"])
    put("HfourCverdict", e4["H4c"]["verdict"])
    put("SthreeInterim", pct(1 - e4["S3_self_chosen_QHS"]["share_choosing"]["S0"]))
    o = e4["observational"]
    put("obsRhoRush", o["spearman_window_length_vs_rush_ratio"][0])
    put("obsPRush", o["spearman_window_length_vs_rush_ratio"][1], "{:.2f}")
    put("obsRhoSubmit", o["spearman_window_length_vs_submit_rate"][0])

    # ---------------- Experiment 5 ----------------
    e5 = load("exp5_summary.json")
    if e5 and all("heldout_ll_per_day_parametric_eb_same_units" in v for v in e5["modules"].values()):
        mods = e5["modules"]
        key = "heldout_ll_per_day_parametric_eb_same_units"
        put("fiveLearned", np.mean([v["heldout_ll_per_day_learned"] for v in mods.values()]), "{:.4f}")
        for m in MODELS:
            put(f"five{m}", np.mean([v[key][m] for v in mods.values()]), "{:.4f}")
        put("fiveDone", str(sum(v["heldout_ll_per_day_learned"] > max(v[key].values()) for v in mods.values())))
        mk = "heldout_ll_per_day_parametric_same_units"
        put("fiveDoneMLE", str(sum(v["heldout_ll_per_day_learned"] > max(v[mk].values()) for v in mods.values())))
        for m in MODELS:
            put(f"fiveMLE{m}", np.mean([v[mk][m] for v in mods.values()]), "{:.4f}")
        put("fiveNmod", str(len(mods)))
        put("fiveNunits", str(e5["n_units_per_module"]))

    # ---------------- robustness ----------------
    cs = load("c_sensitivity.json")
    if cs:
        rr = pl.DataFrame(cs["results"])
        best_c = rr.group_by("module", "model").agg(pl.col("c").sort_by("eb_heldout_ll_per_day").last())
        put("cBestMain", str(int((best_c["c"] == 0.003).sum())))
        put("cCells", str(best_c.height))
        spread = rr.group_by("module", "model").agg((pl.col("eb_heldout_ll_per_day").max() - pl.col("eb_heldout_ll_per_day").min()).alias("d"))
        put("cSpread", milli(float(spread["d"].max())))
        q = rr.filter((pl.col("model") == "QHN") & (pl.col("module") == "DDD")).sort("c")
        put("cShareLow", pct(q["share_eb_beta_lt_0.9"][0]))
        put("cShareHigh", pct(q["share_eb_beta_lt_0.9"][-1]))
    nh = load("numpyro_hier.json")
    if nh and nh["fits"]:
        allfits = [v for r in nh.get("replicates", {"x": nh["fits"]}).values() for v in r.values()]
        put("npFits", str(len(nh["fits"])))
        put("npUnits", str(nh["n_units"]))
        put("npReps", str(min(len(r) for r in nh.get("replicates", {"x": {"0": 0}}).values())))
        put("npMinEss", f"{min(v['ess_mu_min'] for v in allfits):.0f}")
        put("npMaxDiv", str(max(v['divergences'] or 0 for v in allfits)))
        put("npRepRange", "; ".join(
            f"{k.split('_')[0]} {min(m):.2f}--{max(m):.2f}"
            for k, m in ((k, [v["posterior"]["median_delta"]["mean"] for v in r.values()])
                         for k, r in nh.get("replicates", {}).items())) or "not run")

        def _pos(k, r):
            m, eb = [v["posterior"]["median_delta"]["mean"] for v in r.values()], nh["fits"][k]["eb_npmle"]["median_delta"]
            return f"{'below' if eb < min(m) else 'above' if eb > max(m) else 'within'} it in {k.split('_')[0]}"
        put("npEbPos", "; ".join(_pos(k, r) for k, r in nh.get("replicates", {}).items()) or "not run")
        put("npMedDelta", "; ".join(
            f"{k.replace('_', ' ')}: {v['posterior']['median_delta']['mean']:.2f} "
            f"[{v['posterior']['median_delta']['ci95'][0]:.2f}, {v['posterior']['median_delta']['ci95'][1]:.2f}] "
            f"(EB {v['eb_npmle']['median_delta']:.2f})" for k, v in nh["fits"].items()))
        q = {k: v for k, v in nh["fits"].items() if k.endswith("QHN")}
        put("npShareBeta", "; ".join(f"{k.split('_')[0]}: {100 * v['posterior']['share_beta_lt_1']['mean']:.0f}\\,\\% "
                                     f"(EB {100 * v['eb_npmle']['share_beta_lt_1']:.0f}\\,\\%)" for k, v in q.items())
            if q else "not obtained within the compute budget")

    # ---------------- data-design study ----------------
    dd = load("data_design.json")
    if dd and dd["designs"]:
        ds = sorted(dd["designs"].items(), key=lambda kv: int(kv[0]))
        mx = ds[-1]
        put("ddMaxWindows", mx[0])
        put("ddBetaMax", mx[1]["individual_recovery_QHN"]["beta"])
        put("ddDeltaMax", mx[1]["individual_recovery_QHN"]["log_1m_delta"])
        put("ddPowerMax", pct(mx[1]["QHN_generated"]["bootstrap_share_QHN_wins"]))
        put("ddFalseMax", pct(mx[1]["EXP_generated"]["bootstrap_share_QHN_wins"]))
        six = dict(ds).get("6")
        if six:
            put("ddBetaSix", six["individual_recovery_QHN"]["beta"])
            put("ddPowerSix", pct(six["QHN_generated"]["bootstrap_share_QHN_wins"]))
            put("ddFalseSix", pct(six["EXP_generated"]["bootstrap_share_QHN_wins"]))
        ok = [int(k) for k, v in ds if v["individual_recovery_QHN"]["beta"] >= 0.7]
        put("ddWindowsNeeded", str(min(ok)) if ok else f"more than {mx[0]}")

    # ---------------- submission-aware robustness (A7) ----------------
    st = load("subtrunc_summary.json")
    if st:
        put("stUrgDiff", milli(st["tests"]["URG_minus_best"]["diff_ll_per_day"]))
        put("stQhnExp", milli(st["tests"]["QHN_minus_EXP"]["diff_ll_per_day"], 2))
        put("stHypExp", milli(st["tests"]["HYP_minus_EXP"]["diff_ll_per_day"]))
        put("stBest", st["best_discounting_agent"])
        d = st["mean_effort_near_deadline"]
        put("stDipAllZero", d["tau0"]["all_days"])
        put("stDipAllOne", d["tau1"]["all_days"])
        put("stDipTruncZero", d["tau0"]["pre_submission_days"])
        put("stDipTruncOne", d["tau1"]["pre_submission_days"])
        put("stHold", "hold" if all(st["conclusions_hold"][k] for k in ("URG_worse", "HYP_worse_than_EXP")) else "do not all hold")
    tcs = load("trajectory_counts.json")

    # ---------------- session 4 (prereg A8) ----------------
    mc = load("exp4_mechanism.json")
    if mc:
        mz, mp = mc["maps"]["zero"], mc["maps"]["population_median"]
        put("mcMaxCommit", pct(mz["max_commitment_effect"]))
        put("mcPenaltyPop", pct(-mp["split_penalty_range"][0]))
        put("mcPenaltyZero", pct(-mz["split_penalty_range"][0], 1))
        put("mcFpop", mc["f_values"]["population_median"])
        q = mc["fitted_population"]["QHN"]
        put("mcLamPop", q["median_lam"], "{:.1f}")
        put("mcShareUpQHN", pct(q["share_reward_up"]))
        put("mcShareUpLow", pct(q["by_lam_tercile"][0]["share_up"]))
        put("mcShareUpHigh", pct(q["by_lam_tercile"][2]["share_up"]))
        nv = list(mc["share_never_worth_working"]["EXP"].values())
        put("mcNeverMin", pct(min(nv)))
        put("mcNeverMax", pct(max(nv)))
        if "share_precise_low_cost" in mc:
            put("mcPreciseMax", pct(max(mc["share_precise_low_cost"]["QHN"].values()), 1))
    idn = load("identification.json")
    if idn:
        q = [p_ for p_ in idn["points"] if p_["model"] == "QHN"]
        sel = lambda f, lam: [p_["windows_for_se_beta_0.1"] for p_ in q if p_["f"] == f and p_["lam"] == lam]
        put("idPreciseMin", sel(0.03, 100.0) and min(sel(0.03, 100.0)), "{:.0f}")
        put("idPreciseMax", sel(0.03, 100.0) and max(sel(0.03, 100.0)), "{:.0f}")
        put("idNoisyMin", intc(round(min(sel(0.27, 10.0)))))
        put("idNoisyMax", intc(round(max(sel(0.27, 10.0)))))
        put("idShareMoreSix", pct(idn["summary"]["qhn_share_points_needing_more_than_6_windows"]))
        put("idCorrBetaDelta", idn["summary"]["qhn_median_abs_corr_beta_delta"])
        put("idShareCorrHigh", pct(idn["summary"]["qhn_share_points_max_abs_corr_beta_gt_0.7"]))
    ds_ = load("deadline_stakes.json")
    if ds_:
        a = ds_["aligned_on_submission"]
        me = dict(zip(a["days"], a["mean_effort"]))
        put("sbSubPeak", me[0])
        put("sbSubBefore", me[-1])
        put("sbSubAfter", me[1])
        dd_ = dict(zip(ds_["aligned_on_deadline_same_pairs"]["days"], ds_["aligned_on_deadline_same_pairs"]["mean_effort"]))
        put("sbDeadZero", dd_[0])
        put("sbDeadOne", dd_[-1])
        put("sbSubN", intc(a["n_pairs"]))
        tm = {r["timing"]: r for r in ds_["dip_by_submission_timing"]}
        put("sbEarlyZero", tm["before deadline day"]["e0"])
        put("sbEarlyOne", tm["before deadline day"]["e1"])
        put("sbOnZero", tm["on deadline day"]["e0"])
        put("sbOnOne", tm["on deadline day"]["e1"])
        sh = ds_["share_submissions_by_timing"]
        put("sbBothZero", ds_["dip_pairs_not_submitted_early"]["e0"])
        put("sbBothOne", ds_["dip_pairs_not_submitted_early"]["e1"])
        put("sbShareEarly", pct(a["share_before_deadline_day"]))   # of the on-time assignments aligned in Figure 2
        pw = ds_["stakes"]["pooled_within_module"]
        put("sbWeightH", pw["spearman_within_module_weight_H"])
        put("sbRawLevel", pw["spearman_within_module_mean_level"])
        put("sbRawRush", pw["spearman_within_module_rush_ratio"])
        put("sbPartLevel", pw["partial_within_module_mean_level_given_H"])
        put("sbPartRush", pw["partial_within_module_rush_ratio_given_H"])
        put("sbStakesN", pw["n_windows"], "{:d}")
        put("sbZeroN", ds_["stakes"]["weight0_windows"]["n"], "{:d}")
        put("sbZeroRush", ds_["stakes"]["weight0_windows"]["mean_rush_ratio"], "{:.1f}")
        put("sbPosRush", ds_["stakes"]["weighted_windows"]["mean_rush_ratio"], "{:.1f}")
    rl = load("reliability.json")
    if rl and "summary" in rl:
        sm = rl["summary"]
        for key, mac in (("QHN_beta", "Beta"), ("QHN_log_1m_delta", "DeltaQ"), ("EXP_log_1m_delta", "DeltaE"),
                         ("QHN_log_f", "F"), ("QHN_log_lam", "Lam")):
            put(f"rel{mac}Obs", sm[key]["observed_weighted_mean_r"])
            put(f"rel{mac}Sim", sm[key]["model_implied_weighted_mean_r"])
        put("relMinWindows", rl["min_windows"], "{:d}")
        wts = {mod: v["n_units"] for mod, v in rl["modules"].items()}
        for key, m, mac in (("beta", "QHN", "Beta"), ("log_1m_delta", "EXP", "DeltaE"), ("log_f", "QHN", "F")):
            put(f"rel{mac}Truth", sum(wts[mod] * rl["modules"][mod][m]["model_implied"][key]["r_half_with_truth"]
                                      for mod in wts) / sum(wts.values()))
        gaps = {k: v["observed_weighted_mean_r"] - v["model_implied_weighted_mean_r"] for k, v in sm.items()}
        put("relMaxGap", max(abs(v) for v in gaps.values()))
        put("relMaxGapParam", max(gaps, key=lambda k: abs(gaps[k])).replace("_", " ").replace("log 1m delta", "log(1-delta)"))
        put("relN", intc(sum(v["n_units"] for v in rl["modules"].values())))
    ce = load("ceiling.json")
    if ce:
        pc_ = ce["heldout_ll_per_day_same_units"]
        put("ceA", pc_["ceiling_A_state_person"], "{:.4f}")
        put("ceB", pc_["ceiling_B_plus_lags"], "{:.4f}")
        put("ceAgent", pc_["agent_" + ce["best_agent"]], "{:.4f}")
        put("ceBase", pc_["pooled_baseline"], "{:.4f}")
        put("ceAgentName", ce["best_agent"])
        put("ceGapA", ce["ceiling_A_minus_agent_millinats"], "{:.1f}")
        put("ceLagGain", ce["lag_gain_millinats"], "{:.1f}")
        put("ceShare", ce["share_of_ceiling_A_gain_captured_by_agent"] is not None and pct(ce["share_of_ceiling_A_gain_captured_by_agent"]))
    se_ = load("submission_explore.json")
    if se_:
        put("subSimEarlyMin", pct(min(r["simulated"]["more_than_7_days_early"] for r in se_["runs"])))
        put("subObsEarly", pct(se_["observed_on_time"]["more_than_7_days_early"]))
        put("subObsLast", pct(se_["observed_on_time"]["1_3_days_early"] + se_["observed_on_time"]["on_deadline_day"]))
        put("subNRuns", len(se_["runs"]), "{:d}")
    if idn:
        ws = [p_ for p_ in idn["points"] if p_["model"] == "QHN" and "with_submission" in p_
              and p_["lam"] == 10.0 and p_["with_submission"]["expected_submission_day_index"] > 5]
        if ws:
            put("idStopMin", min(p_["with_submission"]["windows_for_se_beta_0.1"] for p_ in ws), "{:.0f}")
            put("idStopMax", max(p_["with_submission"]["windows_for_se_beta_0.1"] for p_ in ws), "{:.0f}")
            put("idNoStopMin", intc(round(min(p_["windows_for_se_beta_0.1"] for p_ in ws))))
            put("idNoStopMax", intc(round(max(p_["windows_for_se_beta_0.1"] for p_ in ws))))
    rv = load("recovery_v3.json")
    if rv and {"EXP", "QHN"} <= set(rv["models"]):
        put("rvJointDelta", rv["models"]["EXP"]["joint"]["disc"])
        put("rvEffDelta", rv["models"]["EXP"]["effort_only"]["disc"])
        put("rvBeta", rv["models"]["QHN"]["joint"]["disc"])
        put("rvGtSeven", pct(rv["models"]["EXP"]["simulated_days_early_share"]["gt7"]))
    vt, gc = load("v3_summary.json"), load("v3_grid_control.json")
    if vt:
        rg = vt["regime_never_worth_working"]["EXP"]
        put("vtRegimeZero", sum(v == 0 for v in rg.values()), "{:d}")
        put("vtRegimeMax", pct(max(rg.values())))
        md = vt["medians"]["EXP"]
        put("vtLamMin", min(v["lam"] for v in md.values()), "{:.0f}")
        put("vtLamMax", max(v["lam"] for v in md.values()), "{:.0f}")
        put("vtFMin", min(v["f"] for v in md.values()), "{:.2f}")
        put("vtFMax", max(v["f"] for v in md.values()), "{:.2f}")
        put("vtDeltaMed", float(np.median([v["disc"] for v in md.values()])), "{:.2f}")
        put("vtHZero", sum(v["h"] == 0 for v in md.values()), "{:d}")
        lam_s_top = max(v["lam_s"] for v in md.values())
        put("vtLamSEdge", sum(v["lam_s"] == lam_s_top for v in md.values()), "{:d}")
        tv = [v["tv"] for v in vt["timing"]["EXP"].values()]
        put("vtTv", vt["tv_EXP_median"])
        put("vtTvMin", min(tv))
        put("vtTvMax", max(tv))
        put("vtTvVtwo", vt["tv_v2_DDD_best"])
        put("vtEffDiff", milli(vt["effort_heldout"]["EXP"]["v3_minus_v2"]["diff_ll_per_day"]))
    if gc:
        put("vtGrid", f"{gc['grid_effect_millinats']:.1f}")
        put("vtSubEff", f"{gc['submission_choice_effect_millinats']:.1f}")
    dr = load("drift.json")
    if dr:
        put("drActFirst", dr["first_vs_last"]["act"][0])
        put("drActLast", dr["first_vs_last"]["act"][1])
        put("drRushFirst", dr["first_vs_last"]["rush"][0], "{:.1f}")
        put("drRushLast", dr["first_vs_last"]["rush"][1], "{:.1f}")
        put("drN", intc(dr["n_students"]))
        put("drNmod", len(dr["per_module"]), "{:d}")
        put("drActFalls", dr["n_modules_activity_falls"], "{:d}")
        put("drRushRises", dr["n_modules_rush_rises"], "{:d}")
    vb = load("v3b_summary.json")
    if vb:
        put("vbEffVsVthree", milli(vb["vs_v3_EXP"]["effort"]["diff_ll_per_day"]))
        put("vbEffVsVtwo", milli(vb["effort_heldout"]["EXP"]["v3_minus_v2"]["diff_ll_per_day"]))
        put("vbEffVsVtwoQHN", milli(vb["effort_heldout"]["QHN"]["v3_minus_v2"]["diff_ll_per_day"]))
        put("vbTv", vb["tv_EXP_median"])
        if vt:
            put("vbShareResolved", pct(vb["vs_v3_EXP"]["effort"]["diff_ll_per_day"]
                                       / -vt["effort_heldout"]["EXP"]["v3_minus_v2"]["diff_ll_per_day"]))
        om = vb["share_omega_ge_half"]["EXP"]
        put("vbOmegaMaj", sum(v > 0.5 for v in om.values()), "{:d}")
        put("vbOmegaMed", float(np.median([v["omega"] for v in vb["medians"]["EXP"].values()])), "{:.2f}")
        rg = vb["regime_never_worth_working"]["EXP"]
        put("vbRegimeMax", pct(max(rg.values())))
        put("vbRegimeMaxMod", max(rg, key=rg.get))
        put("vbRegimeOthersMax", pct(sorted(rg.values())[-2]))
    rvb = load("recovery_v3b.json")
    if rvb and "EXP" in rvb["models"]:
        put("rvbOmega", rvb["models"]["EXP"]["joint"]["omega"])
    rf = load("recovery_v3b_fitted.json")
    if rf:
        put("rfBetaJoint", rf["mean"]["joint"]["beta"])
        put("rfBetaEffort", rf["mean"]["effort_only"]["beta"])
        put("rfOmegaJoint", rf["mean"]["joint"]["omega"])
        put("rfTrueShare", pct(rf["mean"]["joint"]["true_share_beta_lt_1"]))
        put("rfRecShare", pct(rf["mean"]["joint"]["recovered_share_beta_lt_1"]))
        put("rfReps", len(rf["replicates"]), "{:d}")
    pbv = load("present_bias_v3b.json")
    if pbv:
        r_ = pbv["real"]
        put("pbQhnExp", milli(r_["QHN_minus_EXP_joint"]["diff_ll_per_day"]))
        put("pbProbGain", pct(np.exp(r_["QHN_minus_EXP_joint"]["diff_ll_per_day"]) - 1, 1))
        put("pbQhnExpc", milli(r_["QHN_minus_EXPc_joint"]["diff_ll_per_day"]))
        put("pbQhnExpcCI", "[" + ", ".join(milli(x) for x in r_["QHN_minus_EXPc_joint"]["ci95"]) + "]")
        put("pbQhnExpcEff", milli(r_["QHN_minus_EXPc_effort"]["diff_ll_per_day"]))
        put("pbGapClosed", pct(r_["share_of_QHN_EXP_gap_closed_by_EXPc"]))
        put("pbRecExpc", pct(pbv["recovery_DDD"]["EXPc_generated"]["share_resamples_QHN_wins"]))
        put("pbRecQhn", pct(pbv["recovery_DDD"]["QHN_generated"]["share_resamples_QHN_wins"]))
        put("pbVerdict", "supported" if pbv["decision_A11"]["present_bias_supported_population_level_v3b"] else "not supported")
    pba = load("present_bias_recovery_all.json")
    if pba and "max_false_alarm" in pba:
        put("pbaMaxFA", pct(pba["max_false_alarm"]))
        put("pbaMinPower", pct(pba["min_power"]))
        put("pbaNmod", len(pba["modules"]), "{:d}")
        put("pbaNok", pba["n_modules_false_alarm_le_10pct"], "{:d}")
        if "n_modules_real_QHN_better" in pba:
            put("pbaRealBetter", pba["n_modules_real_QHN_better"], "{:d}")
            rd = pba["real_QHN_minus_EXPc_joint_per_day_by_module"].values()
            put("pbaRealMin", milli(min(rd)))
            put("pbaRealMax", milli(max(rd)))
    pn = load("present_bias_nested.json")
    if pn:
        mb = [r["mean_beta"] for r in pn["beta_by_module"]]
        put("pnBetaMin", min(mb))
        put("pnBetaMax", max(mb))
        put("pnJoint", milli(pn["QHNc_minus_EXPc_joint"]["diff_ll_per_day"]))
        put("pnJointCI", "[" + ", ".join(milli(x) for x in pn["QHNc_minus_EXPc_joint"]["ci95"]) + "]")
        put("pnEffort", milli(pn["QHNc_minus_EXPc_effort"]["diff_ll_per_day"]))
    # ---- verdicts of the session-4 pre-registered predictions (appendix table) ----
    def verdict(ok):
        return "supported" if ok else "not supported"
    if mc:
        mz, mp = mc["maps"]["zero"], mc["maps"]["population_median"]
        # A8.1 at the population median f (as pre-registered): (a) gain for β < 1 at high λ; (b) loss at the lowest λ for every β
        put("vAeightOneA", verdict(mp["share_cells_reward_up_beta_lt_1"] > 0)
            + (" (supported without start cost)" if mz["share_cells_reward_up_beta_lt_1"] > 0 else ""))
        put("vAeightOneB", verdict(all(row[0] < 0 for row in mp["delta_mean_reward"])))
    if rl and "summary" in rl:
        sm = rl["summary"]
        put("vAeightTwoA", verdict(sm["QHN_log_f"]["observed_weighted_mean_r"] >= 0.5 and sm["QHN_log_lam"]["observed_weighted_mean_r"] >= 0.5))
        disc_lower = all(rl["modules"][m]["QHN"]["observed"]["beta"]["split_half_r"]
                         < min(rl["modules"][m]["QHN"]["observed"]["log_f"]["split_half_r"],
                               rl["modules"][m]["QHN"]["observed"]["log_lam"]["split_half_r"]) for m in rl["modules"])
        put("vAeightTwoB", verdict(disc_lower))
        put("vAeightTwoC", verdict(all(abs(v["observed_weighted_mean_r"] - v["model_implied_weighted_mean_r"]) < 0.15 for v in sm.values())))
    if idn:
        put("vAeightThree", f"supported at {pct(idn['summary']['qhn_share_points_max_abs_corr_beta_gt_0.7'])} of parameter points")
    ddy = load("dday_summary.json")
    if ddy:
        put("vAeightFourA", verdict(ddy["prereg_A8_4"]["d_negative_every_module"]))
        put("vAeightFourB", verdict(ddy["prereg_A8_4"]["every_agent_improves"]))
        put("vAeightFourC", verdict(ddy["conclusions_hold"]))
    if ds_:
        pw = ds_["stakes"]["pooled_within_module"]
        put("vAeightFiveA", verdict(pw["partial_within_module_mean_level_given_H"] > 0.1))
        put("vAeightFiveB", verdict(ds_["stakes"]["weight0_windows"]["share_windows_rush_ratio_gt_1"] == 1.0))
    if ce:
        put("vAeightSix", verdict(ce["ceiling_A_minus_agent_millinats"] / 1000 > ce["heldout_ll_per_day_same_units"]["agent_" + ce["best_agent"]]
                                   - ce["heldout_ll_per_day_same_units"]["pooled_baseline"]))
    if vt and "prereg_A9" in vt:
        put("vAnineOne", verdict(vt["prereg_A9"]["1_regime_lower_in_5_of_7"]))
        put("vAnineTwo", verdict(vt["prereg_A9"]["2_tv_below_0.3"]))
    if vb and "prereg_A10" in vb:
        put("vAtenOne", verdict(vb["prereg_A10"]["1_effort_gain_ge_40_millinats"]))
        put("vAtenTwo", verdict(vb["prereg_A10"]["2_tv_le_0.40"]))
        put("vAtenThree", verdict(vb["prereg_A10"]["3_omega_ge_half_majority_in_5_of_7"]))
    if pbv:
        put("vAelevenRule", verdict(pbv["decision_A11"]["present_bias_supported_population_level_v3b"]))
        put("vAelevenHalf", verdict(pbv["decision_A11"]["EXPc_closes_half_of_gap"]))
    if pn:
        put("vAtwelveOne", verdict(pn["prereg_A12"]["mean_beta_lt_0.9_in_5_of_7"]))
        put("vAtwelveTwo", verdict(pn["prereg_A12"]["QHNc_beats_EXPc_joint"]))
    dy = load("dday_summary.json")
    if dy:
        put("dyNZero", dy["n_modules_d_zero"], "{:d}")
        put("dyTerms", dy["terms_text"])
        put("dyGain", milli(dy["gain_best_agent_ll_per_day"], 2))
        put("dyHold", "hold" if dy["conclusions_hold"] else "do not all hold")


    # ---------------- session 5 (prereg A13–A15) ----------------
    if rf and "summary" in rf:
        jb, eb_ = rf["summary"]["joint_beta_r"], rf["summary"]["effort_only_beta_r"]
        put("raJointMin", min(jb.values()))
        put("raJointMax", max(jb.values()))
        put("raEffMin", min(eb_.values()))
        put("raEffMax", max(eb_.values()))
        put("raNok", rf["summary"]["n_modules_joint_r_ge_0.6"], "{:d}")
    HBW = "_wide" if all(path(f"results/hb_{x}_wide.json").exists() for x in ("main", "supp", "bootstrap")) else ""
    put("hbGrid", "wide" if HBW else "original", "{}")
    for study, tag in (("main", "Main"), ("supp", "Supp")):
        h = load(f"hb_{study}{HBW}.json")
        if not h or "primary" not in h:
            continue
        put(f"hb{tag}N", sum(h["n"].values()), "{:d}")
        put(f"hb{tag}Nnod", h["n"]["NoDeadlines"], "{:d}")
        put(f"hb{tag}Nexo", h["n"]["Exogenous"], "{:d}")
        put(f"hb{tag}R", h["earnings_per_page"], "{:.2f}")
        put(f"hb{tag}RecExp", pct(h["recovery"]["EXP"]["share_generating_model_wins"]))
        put(f"hb{tag}RecQhn", pct(h["recovery"]["QHN"]["share_generating_model_wins"]))
        pr = h["primary"]
        put(f"hb{tag}Diff", milli(pr["QHN_minus_EXP_per_day"]))
        put(f"hb{tag}DiffCI", "[" + ", ".join(milli(x) for x in pr["ci95"]) + "]")
        put(f"hb{tag}ShareBetter", pct(pr["share_participants_QHN_better"]))
        put(f"hb{tag}BetaShare", pct(h["fit_NoDeadlines"]["QHN"]["share_beta_lt_1"]))
        put(f"hb{tag}BetaMean", h["fit_NoDeadlines"]["QHN"]["population_mean"]["disc"])
        oe, pe_ = h["observed_effects"], h["predicted_effects"]
        for k, mk in (("pages_completed", "Pages"), ("late_days", "Late"), ("share_near_deadline", "Near")):
            fmt = "{:+.1f}" if mk != "Near" else "{:+.2f}"
            put(f"hb{tag}Obs{mk}", oe[k]["diff"], fmt)
            put(f"hb{tag}Obs{mk}CI", "[" + ", ".join(fmt.format(x) for x in oe[k]["ci95"]) + "]")
            put(f"hb{tag}Qhn{mk}", pe_["QHN"][k], fmt)
            put(f"hb{tag}Exp{mk}", pe_["EXP"][k], fmt)
        al, ae = h["aligned_on_task_submission_NoDeadlines"], h["aligned_on_end_NoDeadlines"]
        put(f"hb{tag}SubPeak", dict(zip(al["days"], al["mean_pages"]))[0], "{:.1f}")
        put(f"hb{tag}EndPeak", dict(zip(ae["days"], ae["mean_pages"]))[0], "{:.1f}")
        put(f"hb{tag}Commit", pct(h["endogenous_share_any_interim_deadline"]))

    ev = load("exp4_v3b.json")
    if ev and "pooled_QHN" in ev:
        put("evPos", ev["n_modules_QHN_benefit_positive"], "{:d}")
        put("evRho", ev["pooled_QHN"]["spearman_beta_benefit"])
        qb = [v["QHN"]["mean_benefit"] for v in ev["modules"].values()]
        xb = [v["EXP"]["mean_benefit"] for v in ev["modules"].values()]
        put("evQMin", pct(min(qb), 1))
        put("evQMax", pct(max(qb), 1))
        put("evXMin", pct(min(xb), 1))
        put("evXMax", pct(max(xb), 1))
        put("evXPos", sum(v > 0 for v in xb), "{:d}")
        bb = ev["pooled_QHN"]["benefit_by_beta"]
        tot = sum(r["len"] for r in bb)
        low = [r for r in bb if r["b"] <= 0.2]
        put("evLowShare", pct(sum(r["len"] for r in low) / tot))

    pc2 = load("present_bias_controls.json")
    if pc2:
        a = pc2["A13_2"]
        put("hcHypExp", milli(a["HYPc_minus_EXPc_joint"]["diff_ll_per_day"]))
        put("hcHypExpCI", "[" + ", ".join(milli(x) for x in a["HYPc_minus_EXPc_joint"]["ci95"]) + "]")
        put("hcQhnHyp", milli(a["QHN_minus_HYPc_joint"]["diff_ll_per_day"]))
        put("hcQhnHypCI", "[" + ", ".join(milli(x) for x in a["QHN_minus_HYPc_joint"]["ci95"]) + "]")
        put("hcQhnHypEff", milli(a["QHN_minus_HYPc_effort"]["diff_ll_per_day"]))
        put("hcVerdict", "supported" if a["prediction_HYPc_beats_EXPc"] else "not supported")
        if "QHNc_minus_HYPc_joint" in a:
            put("hcQhncHyp", milli(a["QHNc_minus_HYPc_joint"]["diff_ll_per_day"]))
            put("hcQhncHypCI", "[" + ", ".join(milli(x) for x in a["QHNc_minus_HYPc_joint"]["ci95"]) + "]")
        put("hcClaim", "the quasi-hyperbolic form specifically" if a["QHN_minus_HYPc_joint"]["ci95"][0] > 0
            else "decreasing impatience in general rather than the quasi-hyperbolic form specifically")
        c = pc2["A13_3"]
        for coh, tag in (("2013", "Three"), ("2014", "Four")):
            put(f"cc{tag}", milli(c["cohorts"][coh]["pooled"]["diff_ll_per_day"]))
            put(f"cc{tag}CI", "[" + ", ".join(milli(x) for x in c["cohorts"][coh]["pooled"]["ci95"]) + "]")
        put("ccN", c["n_module_cohorts"], "{:d}")
        put("ccPos", c["n_module_cohorts_positive"], "{:d}")
        put("ccCIpos", c["n_module_cohorts_ci_above_0"], "{:d}")
        put("ccVerdictA", "supported" if c["prediction_both_cohorts_ci_above_0"] else "not supported")
        put("ccVerdictB", "supported" if c["prediction_ge_10_of_13_positive"] else "not supported")
        put("ccClaimShort", (f"replicates when 2013 and 2014 are refitted separately ({c['n_module_cohorts_positive']} of "
                             f"{c['n_module_cohorts']} module-cohorts positive)") if c["prediction_both_cohorts_ci_above_0"]
            else "does not replicate in both cohorts")
    pv = load("exp3_v3b.json")
    if pv:
        r_ = pv["results"]
        put("pvAucZero", r_["M0_v2_params"]["auc_mean"], "{:.3f}")
        put("pvAucOne", r_["M1_v2_plus_v3b"]["auc_mean"], "{:.3f}")
        put("pvAucTwo", r_["M2_v3b_params"]["auc_mean"], "{:.3f}")
        put("pvRaw", r_["raw_lightgbm"]["auc_mean"], "{:.3f}")
        put("pvRawPlus", r_["raw_plus_v3b_lightgbm"]["auc_mean"], "{:.3f}")
        put("pvGain", pv["auc_gain_M1_minus_M0"]["mean"], "{:+.3f}")
        cb = pv["standardised_coefficients_M1"]["v3_beta"]
        put("pvBeta", cb["coef"], "{:+.2f}")
        put("pvBetaCI", "[" + ", ".join(f"{x:+.2f}" for x in cb["ci95"]) + "]")
        put("pvN", intc(pv["n_units"]))
        put("pvVerdictA", "supported" if pv["prereg_A13_4"]["auc_gain_gt_0.005"] else "not supported")
        put("pvVerdictB", "supported" if pv["prereg_A13_4"]["beta_coefficient_negative"] else "not supported")
    lb = load("lowbeta_check.json")
    if lb:
        put("lbMassLow", pct(lb["mass_beta_le_0.1"]))
        put("lbGain", milli(lb["joint_gain_vs_v3b"]["diff_ll_per_day"], 2))
        put("lbSign", "keeps" if lb["qhn_minus_expc_positive"] else "loses")
        put("lbMeanBeta", lb["mean_beta"])
        if "diagnostic" in lb:
            dg = lb["diagnostic"]
            put("lbEffGain", milli(dg["effort_gain"]["diff_ll_per_day"], 2))
            put("lbSubGain", milli(dg["submission_gain_per_day"], 1))
            put("lbBetaOld", dg["posterior_means"]["beta"]["v3b"])
            put("lbBetaNew", dg["posterior_means"]["beta"]["lowbeta"])
    hm, hs = load(f"hb_main{HBW}.json"), load(f"hb_supp{HBW}.json")
    if hm and hs and "predicted_effects" in hm and "predicted_effects" in hs:
        closer = sum(abs(h["predicted_effects"]["QHN"][k] - h["observed_effects"][k]["diff"])
                     < abs(h["predicted_effects"]["EXP"][k] - h["observed_effects"][k]["diff"])
                     for h in (hm, hs) for k in ("pages_completed", "late_days"))
        put("hbCloser", "on both outcomes in both studies" if closer == 4 else f"in {closer} of 4 outcome-study comparisons")
    if rf and "prereg_A13_1" in rf:
        put("vAthirteenOneA", verdict(rf["prereg_A13_1"]["r_ge_0.6_in_5_of_7"]))
        put("vAthirteenOneB", verdict(rf["prereg_A13_1"]["joint_gt_effort_in_all"]))
    if ev and "prereg_A13_5" in ev:
        put("vAthirteenFiveA", verdict(ev["prereg_A13_5"]["benefit_in_5_of_7"]))
        put("vAthirteenFiveB", verdict(ev["prereg_A13_5"]["spearman_beta_benefit_negative"]))
    if hm and hs and "primary" in hm and "primary" in hs:
        put("vAfourteenOne", f"{hm['primary']['verdict']} (Main); {hs['primary']['verdict']} (Supplemental)")
        put("vAfourteenTwo", "supported in both studies" if hm["secondary_QHN_closer_on_pages"] and hs["secondary_QHN_closer_on_pages"]
            else "not supported in both studies")
    if HBW:                                              # A18.3: the original (narrow exponential grid) numbers
        ho, hbo = {x: load(f"hb_{x}.json") for x in ("main", "supp")}, load("hb_bootstrap.json")
        for study, tag in (("main", "Main"), ("supp", "Supp")):
            put(f"hb{tag}DiffOrig", milli(ho[study]["primary"]["QHN_minus_EXP_per_day"]))
            put(f"hb{tag}POrig", hbo["studies"][study]["p_value"], "{:.3f}")
            put(f"hb{tag}ExpShift", milli(load(f"hb_{study}_wide.json")["primary"]["exogenous_marginal_ll_per_day"]["EXP"]
                                          - ho[study]["primary"]["exogenous_marginal_ll_per_day"]["EXP"]))
            put(f"hb{tag}RecExpOrig", pct(ho[study]["recovery"]["EXP"]["share_generating_model_wins"]))
        put("hbPooledPOrig", hbo["pooled"]["p_value"], "{:.3f}")
    hbb = load(f"hb_bootstrap{HBW}.json")
    if hbb and "pooled" in hbb:
        for study, tag in (("main", "Main"), ("supp", "Supp")):
            b = hbb["studies"][study]
            put(f"hb{tag}P", b["p_value"], "{:.3f}")
            put(f"hb{tag}Power", pct(b["power_at_0.05"]))
        put("hbPooledP", hbb["pooled"]["p_value"], "{:.3f}")
        put("vAfifteen", f"p = {hbb['studies']['main']['p_value']:.3f} (Main), {hbb['studies']['supp']['p_value']:.3f} "
                         f"(Supplemental), {hbb['pooled']['p_value']:.3f} (pooled)")
        put("hbNrep", hbb["n_replications"], "{:d}")

    # ---------------- A17: free submission precision (session 5) ----------------
    sp = load("submission_precision.json")
    if sp:
        ci = lambda x: "[" + ", ".join(milli(v) for v in x["ci95"]) + "]"
        put("spJoint", milli(sp["QHNcs_minus_EXPcs_joint"]["diff_ll_per_day"]))
        put("spJointCI", ci(sp["QHNcs_minus_EXPcs_joint"]))
        put("spEff", milli(sp["QHNcs_minus_EXPcs_effort"]["diff_ll_per_day"]))
        put("spEffCI", ci(sp["QHNcs_minus_EXPcs_effort"]))
        put("spShare", pct(sp["QHNcs_minus_EXPcs_joint"]["share_students_first_better"]))
        put("spModPos", sp["n_modules_joint_ci_above_0"], "{:d}")
        put("spExpGain", milli(sp["EXP_free_lam_s_gain"]["diff_ll_per_day"]))
        put("spQhnGain", milli(sp["QHN_free_lam_s_gain_vs_v3bcq"]["diff_ll_per_day"]))
        pm = sp["population_mean"]
        put("spBeta", pm["QHNcs_mean_beta"])
        put("spMassMin", pct(pm["QHNcs_mass_beta_min"]))
        put("spMassOne", pct(pm["QHNcs_mass_beta_1"]))
        put("spLamSQhn", 10 ** pm["QHNcs_mean_log10_lam_s"], "{:,.0f}")
        put("spLamSExp", 10 ** pm["EXPcs_mean_log10_lam_s"], "{:,.0f}")
        put("spVerdict", "kept" if sp["prereg_A17"]["claim_kept"] else "withdrawn")
        if "progression" in sp:
            pr = sp["progression"]
            put("spProgN", intc(pr["n_units"]))
            tl = ["% AUTO-GENERATED by scripts/14_paper_numbers.py from results/submission_precision.json -- do not edit.",
                  r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}lll@{}}", r"\toprule",
                  r"Comparison (present-biased minus exponential agent) & all choices & effort only \\",
                  r"\midrule"]
            # plain labels, in the order of the story told in the paper (the fixed-precision hyperbolic row is omitted)
            short = {"beta-delta vs exponential (v3b)": r"1.\ First comparison (cost and hand-in precision fixed)",
                     "beta-delta vs exponential with free cost (A11)": r"2.\ Cost free for the exponential agent only",
                     "both with free cost (A12)": r"3.\ Cost free for both agents",
                     "beta axis extended to 0.05 (A16)": r"4.\ As row 2, with $\beta$ allowed down to 0.05",
                     "both with free cost and submission precision (A17)": r"5.\ Cost and hand-in precision free for both",
                     "beta-delta vs wide exponential grid (A18.2)": r"6.\ + exponential agent on a 3$\times$ larger grid",
                     "hyperbolic, free cost and submission precision (A17.4)": r"Hyperbolic instead of $\beta$-$\delta$ (as row 5)",
                     "beta-delta with delta = 1, free cost and submission precision (A17.8)":
                         r"$\beta$-$\delta$ with $\delta=1$ (as row 5)"}
            rows = {r["label"]: r for r in pr["rows"]}
            for k, lab in short.items():
                if k not in rows:
                    continue
                if k.startswith("hyperbolic, free"):
                    tl.append(r"\midrule")
                r = rows[k]
                b = (r"\textbf{", "}") if "A18.2" in k else ("", "")
                tl.append(f"{lab} & {b[0]}{milli(r['joint']['diff_ll_per_day'])} {ci(r['joint'])}{b[1]} & "
                          f"{milli(r['effort']['diff_ll_per_day'])} {ci(r['effort'])} \\\\")
            tl += [r"\bottomrule", r"\end{tabular}"]
            path("paper/table_controls.tex").write_text("\n".join(tl) + "\n")
    og = load("offgrid_false_alarm.json")                # A18.1
    if og and "prereg_A18_1" in og:
        fa = [v["QHNcs_minus_EXPcs_per_day"] for v in og["modules"].values()]
        rr = [v["real_QHNcs_minus_EXPcs_per_day"] for v in og["modules"].values()]
        put("ogMin", milli(min(fa)))
        put("ogMax", milli(max(fa)))
        put("ogRealMin", milli(min(rr)))
        put("ogRealMax", milli(max(rr)))
        put("ogNok", og["n_modules_below_half"], "{:d}")
        put("ogMaxRatio", pct(max(f / r for f, r in zip(fa, rr))))
        put("vAeighteenOne", verdict(og["prereg_A18_1"]["below_half_in_5_of_7"]))
    isr = load("isila_replication.json")                 # A19: independent descriptive replication
    if isr and "prereg_A19" in isr:
        po, vw = isr["pooled"], isr["robustness_viewed_events_only"]
        put("isLearners", intc(isr["n_learners"]), "{}")
        put("isEvents", intc(isr["n_events"]), "{}")
        put("isCourses", isr["n_courses"], "{:d}")
        put("isUniversities", isr["n_universities"], "{:d}")
        put("isSubDays", intc(po["n_submission_days"]), "{}")
        put("isSubLearners", intc(po["n_learners"]), "{}")
        put("isDayZero", po["mean_activity"]["0"], "{:.1f}")
        put("isDayBefore", po["mean_activity"]["-1"], "{:.1f}")
        put("isDayAfter", po["mean_activity"]["1"], "{:.1f}")
        put("isViewZero", vw["mean_activity"]["0"], "{:.1f}")
        put("isViewBefore", vw["mean_activity"]["-1"], "{:.1f}")
        put("isViewAfter", vw["mean_activity"]["1"], "{:.1f}")
        put("isUniOk", isr["prereg_A19"]["n_universities_same_sign"], "{:d}")
        put("isUniN", isr["prereg_A19"]["n_universities_qualifying"], "{:d}")
        put("vAnineteenOne", verdict(isr["prereg_A19"]["A19_1_peak_on_submission_day"]))
        put("vAnineteenTwo", verdict(isr["prereg_A19"]["A19_2_universities"]))
    so = load("sophistication.json")                     # A20: naive or sophisticated?
    if so and "prereg_A20" in so:
        pr20 = so["prereg_A20"]
        put("sqInfo", pr20["A20_1_n_informative_modules"], "{:d}")
        put("sqMinWin", pct(min(v[f"{g}_generated"]["share_resamples_generating_wins"]
                                for v in so["discriminability"].values() for g in ("QHNsoft", "QHS"))))
        put("sqDiff", milli(so["QHS_minus_QHNsoft"]["joint"]["diff_ll_per_day"]))
        put("sqDiffCI", ci(so["QHS_minus_QHNsoft"]["joint"]))
        put("sqDiffEff", milli(so["QHS_minus_QHNsoft"]["effort"]["diff_ll_per_day"]))
        put("sqLabel", pr20["A20_2_pooled_label"], "{}")
        put("sqModNaive", sum(v == "naive" for v in pr20["A20_2_module_labels_informative_only"].values()), "{:d}")
        put("sqNaiveShare", pct(1 - so["QHS_minus_QHNsoft"]["joint"]["share_students_first_better"]))
        put("sqNaiveExp", milli(so["QHNsoft_minus_EXPsoft"]["joint"]["diff_ll_per_day"]))
        put("sqNaiveExpCI", ci(so["QHNsoft_minus_EXPsoft"]["joint"]))
        put("sqNaiveExpEff", milli(so["QHNsoft_minus_EXPsoft"]["effort"]["diff_ll_per_day"]))
        put("sqSophExp", milli(so["QHS_minus_EXPsoft"]["joint"]["diff_ll_per_day"]))
        put("sqSophExpCI", ci(so["QHS_minus_EXPsoft"]["joint"]))
        put("sqModPos", pr20["A20_3_n_modules_positive"], "{:d}")
        put("sqSoftMax", milli(so["QHNsoft_minus_QHNcs"]["joint"]["diff_ll_per_day"]))
        put("sqSoftMaxCI", ci(so["QHNsoft_minus_QHNcs"]["joint"]))
        put("sqBetaNaive", so["population_mean_beta"]["QHNsoft"])
        put("sqBetaSoph", so["population_mean_beta"]["QHS"])
        put("vAtwentyOne", f"informative in {pr20['A20_1_n_informative_modules']} of 7 modules", "{}")
        put("vAtwentyTwo", pr20["A20_2_pooled_label"], "{}")
        put("vAtwentyThree", verdict(pr20["A20_3_beats_EXPsoft"]))
    if sp and "mass_outside_EXPcs_range" in sp:
        mo = sp["mass_outside_EXPcs_range"].values()
        put("spOutMin", pct(min(mo)))
        put("spOutMax", pct(max(mo)))
    if sp and "A18_2" in sp:                             # A18.2: wide exponential grid
        w = sp["A18_2"]
        put("gwJoint", milli(w["QHNcs_minus_EXPw_joint"]["diff_ll_per_day"]))
        put("gwProbGain", pct(np.exp(w["QHNcs_minus_EXPw_joint"]["diff_ll_per_day"]) - 1, 1))   # same advantage as a probability ratio
        put("gwJointCI", ci(w["QHNcs_minus_EXPw_joint"]))
        put("gwEff", milli(w["QHNcs_minus_EXPw_effort"]["diff_ll_per_day"]))
        put("gwEffCI", ci(w["QHNcs_minus_EXPw_effort"]))
        put("gwExpGain", milli(w["EXPw_minus_EXPcs_joint"]["diff_ll_per_day"]))
        put("gwModPos", w["n_modules_ci_above_0"], "{:d}")
        put("gwShare", pct(w["QHNcs_minus_EXPw_joint"]["share_students_first_better"]))
        put("gwVerdict", "kept" if w["prereg_A18"]["claim_kept"] else "withdrawn")
        put("vAeighteenTwo", verdict(w["prereg_A18"]["QHNcs_beats_EXPw_ci_above_0"]))
    rl = load("recovery_free_lam_s.json")
    if rl and "summary" in rl:
        s_ = rl["summary"]
        put("rlJointMin", s_["joint_beta_r_min"])
        put("rlJointMax", s_["joint_beta_r_max"])
        put("rlEffMin", s_["effort_beta_r_min"])
        put("rlEffMax", s_["effort_beta_r_max"])
        put("rlNok", s_["n_modules_joint_r_ge_0.6"], "{:d}")
        ls = s_["joint_log_lam_s_r"].values()
        put("rlLamSMin", min(ls))
        put("rlLamSMax", max(ls))
        put("vAseventeenTwo", verdict(rl["prereg_A17_2"]["r_ge_0.6_in_5_of_7"]))
    pf = load("present_bias_recovery_free_lam_s.json")
    if pf and "max_false_alarm" in pf:
        put("pfMaxFA", pct(pf["max_false_alarm"]))
        put("pfMinPower", pct(pf["min_power"]))
        put("pfNok", pf["n_modules_false_alarm_le_10pct"], "{:d}")
        put("pfNmod", len(pf["modules"]), "{:d}")
        put("vAseventeenThree", verdict(pf["prereg_A17_3"]["false_alarm_le_10pct_in_all"]))
    fc = load("free_lam_s_controls.json")
    if fc and "A17_4" in fc:
        a = fc["A17_4"]
        put("fhHypExp", milli(a["HYPcs_minus_EXPcs_joint"]["diff_ll_per_day"]))
        put("fhHypExpCI", "[" + ", ".join(milli(x) for x in a["HYPcs_minus_EXPcs_joint"]["ci95"]) + "]")
        put("fhQhnHyp", milli(a["QHNcs_minus_HYPcs_joint"]["diff_ll_per_day"]))
        put("fhQhnHypCI", "[" + ", ".join(milli(x) for x in a["QHNcs_minus_HYPcs_joint"]["ci95"]) + "]")
        put("fhQhnHypEff", milli(a["QHNcs_minus_HYPcs_effort"]["diff_ll_per_day"]))
        put("fhQhnHypEffCI", "[" + ", ".join(milli(x) for x in a["QHNcs_minus_HYPcs_effort"]["ci95"]) + "]")
        put("vAseventeenFourA", verdict(a["prediction_HYPcs_beats_EXPcs"]))
        put("fhForm", {"beta-delta": r"the $\beta$-$\delta$ form", "hyperbolic": "the hyperbolic form",
                       "undetermined": "neither form"}[a["form"]])
    if fc and "A17_8" in fc:
        a = fc["A17_8"]
        for key, tag in (("QHN1cs_minus_EXPcs", "Exp"), ("QHN1cs_minus_HYPcs", "Hyp")):
            for part, ptag in (("joint", ""), ("effort", "Eff")):
                put(f"fq{tag}{ptag}", milli(a[f"{key}_{part}"]["diff_ll_per_day"]))
                put(f"fq{tag}{ptag}CI", "[" + ", ".join(milli(x) for x in a[f"{key}_{part}"]["ci95"]) + "]")
        put("fqHypPos", sum(v["ci95"][0] > 0 for v in a["modules_QHN1cs_minus_HYPcs_joint"].values()), "{:d}")
        put("vAseventeenEightA", verdict(a["prediction_QHN1cs_beats_EXPcs"]))
        put("fqForm", {"beta-delta": r"the $\beta$-$\delta$ form", "hyperbolic": "the hyperbolic form",
                       "undetermined": "neither form"}[a["form"]])
        put("vAseventeenEightB", {"beta-delta": r"$\beta$-$\delta$", "hyperbolic": "hyperbolic",
                                  "undetermined": "undetermined"}[a["form"]])
    if fc and "A17_5" in fc:
        c = fc["A17_5"]
        for coh, tag in (("2013", "Three"), ("2014", "Four")):
            put(f"fc{tag}", milli(c["cohorts"][coh]["pooled"]["diff_ll_per_day"]))
            put(f"fc{tag}CI", "[" + ", ".join(milli(x) for x in c["cohorts"][coh]["pooled"]["ci95"]) + "]")
        put("fcN", c["n_module_cohorts"], "{:d}")
        put("fcPos", c["n_module_cohorts_positive"], "{:d}")
        put("fcCIpos", c["n_module_cohorts_ci_above_0"], "{:d}")
        put("vAseventeenFiveA", verdict(c["prediction_both_cohorts_ci_above_0"]))
        put("vAseventeenFiveB", verdict(c["prediction_ge_10_of_13_positive"]))
    if sp:
        put("vAseventeen", f"{'supported' if sp['prereg_A17']['claim_kept'] else 'not supported'} "
                           f"({milli(sp['QHNcs_minus_EXPcs_joint']['diff_ll_per_day'])} millinats/day): claim "
                           f"{'kept' if sp['prereg_A17']['claim_kept'] else 'withdrawn'}")
    fv = load("exp3_free_lam_s.json")                    # A17.6
    if fv and "prereg_A17_6" in fv:
        r_ = fv["results"]
        put("fvAucZero", r_["M0_v2_params"]["auc_mean"], "{:.3f}")
        put("fvAucOne", r_["M1_v2_plus_v3b"]["auc_mean"], "{:.3f}")
        put("fvAucTwo", r_["M2_v3b_params"]["auc_mean"], "{:.3f}")
        put("fvRaw", r_["raw_lightgbm"]["auc_mean"], "{:.3f}")
        put("fvRawPlus", r_["raw_plus_v3b_lightgbm"]["auc_mean"], "{:.3f}")
        put("fvGain", fv["auc_gain_M1_minus_M0"]["mean"], "{:+.3f}")
        sc = fv["standardised_coefficients_M1"]
        for key, tag in (("v3_beta", "Beta"), ("v3_log_lam_s", "LamS")):
            put(f"fv{tag}", sc[key]["coef"], "{:+.2f}")
            put(f"fv{tag}CI", "[" + ", ".join(f"{x:+.2f}" for x in sc[key]["ci95"]) + "]")
        put("vAseventeenSixA", verdict(fv["prereg_A17_6"]["auc_gain_gt_0.005"]))
        put("vAseventeenSixB", verdict(fv["prereg_A17_6"]["beta_coefficient_negative"]))
    fe = load("exp4_free_lam_s.json")                    # A17.7 (simulation)
    if fe and "prereg_A17_7" in fe:
        qb = [v["QHN"]["mean_benefit"] for v in fe["modules"].values()]
        xb = [v["EXP"]["mean_benefit"] for v in fe["modules"].values()]
        put("feQMin", pct(min(qb), 1))
        put("feQMax", pct(max(qb), 1))
        put("feXMin", pct(min(xb), 1))
        put("feXMax", pct(max(xb), 1))
        put("fePos", fe["n_modules_QHN_benefit_positive"], "{:d}")
        put("feXPos", sum(v > 0 for v in xb), "{:d}")
        put("feRho", fe["pooled_QHN"]["spearman_beta_benefit"])
        put("vAseventeenSevenA", verdict(fe["prereg_A17_7"]["benefit_in_5_of_7"]))
        put("vAseventeenSevenB", verdict(fe["prereg_A17_7"]["spearman_beta_benefit_negative"]))

    # ---------------- v1 (appendix) ----------------
    v1 = json.loads(path("results/v1/exp2_summary.json").read_text())
    for m in MODELS:
        put(f"vOneWin{m}", pct(v1["H2_all_units"]["share"][m]))
    put("vOneBetaMedian", v1["fitted_param_medians_full"]["QHN"]["disc"])
    put("vOneRegionQHN", pct(v1["share_units_full_fit_inside_region_by_model"]["QHN"], 1))
    put("vOnePopBASE", v1["heldout_ll_per_day_population"]["BASE"], "{:.3f}")
    put("vOnePopEXP", v1["heldout_ll_per_day_population"]["EXP"], "{:.3f}")

    out = path("paper/numbers.tex")
    lines = ["% AUTO-GENERATED by scripts/14_paper_numbers.py from results/ -- do not edit by hand."]
    # a hyphen before a digit is a minus sign (text or math mode); "3--5" ranges and words are left alone
    lines += [f"\\newcommand{{\\{k}}}{{{re.sub(r'(?<![-0-9A-Za-z])-(?=[0-9.])', lambda _: chr(92) + 'ensuremath{-}', v)}}}"
              for k, v in sorted(MACROS.items())]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(MACROS)} macros to {out}; missing: {[k for k, v in MACROS.items() if v == '??']}")
