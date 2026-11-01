"""Step 14: export every number used in the paper as LaTeX macros (paper/numbers.tex).

The paper never contains a typed result (CLAUDE.md §1.1): it uses \\NUM{...} macros generated here
from results/*.json|csv. Missing inputs produce a visible "??" macro instead of a number.
"""
import json
import re

import polars as pl

from akrasia.config import path

MACROS: dict[str, str] = {}


def load(name):
    p = path(f"results/{name}")
    return json.loads(p.read_text()) if p.exists() else None


def put(name: str, value, fmt: str = "{:.2f}"):
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"macro names must be letters only: {name}")
    if value is None:
        MACROS[name] = "??"
    elif isinstance(value, str):
        MACROS[name] = value
    else:
        MACROS[name] = fmt.format(value)


def intc(v):
    return f"{int(v):,}".replace(",", "{,}")


def pct(v, d=0):
    return f"{100 * v:.{d}f}\\,\\%"


if __name__ == "__main__":
    dc, tc = load("data_counts.json"), load("trajectory_counts.json")
    if dc:
        put("nRegistrations", intc(dc["registrations_student_presentation"]))
        put("nUniqueStudents", intc(dc["unique_students"]))
        put("nVleRows", intc(dc["tables"]["studentVle"]["rows"]))
    if tc:
        for k, m in [("windows_after_h_min", "nWindows"), ("pairs_final", "nPairs"),
                     ("student_presentations_final", "nUnits"), ("pairs_all_registrations_x_windows", "nPairsAll"),
                     ("pairs_registered_until_deadline", "nPairsRegistered"), ("pairs_not_banked", "nPairsNotBanked"),
                     ("pairs_with_zero_study_clicks", "nPairsZero")]:
            put(m, intc(tc[k]))
        put("shareZeroDays", pct(tc["share_zero_days"]))
    sh = path("results/exp1_last3_share.csv")
    if sh.exists():
        s = pl.read_csv(sh)
        allr = s.filter(pl.col("code_module") == "ALL").row(0, named=True)
        put("lastThreeShare", pct(allr["share_effort_ratio_of_sums"], 1))
        put("lastThreeUniform", pct(allr["uniform_baseline"], 1))
        put("lastThreeShareMax", pct(s.filter(pl.col("code_module") != "ALL")["share_effort_ratio_of_sums"].max(), 1))
        put("lastThreeShareMin", pct(s.filter(pl.col("code_module") != "ALL")["share_effort_ratio_of_sums"].min(), 1))
    cl = load("exp1_clusters.json")
    if cl:
        put("kClusters", str(cl["k_chosen"]))
        put("silhouetteK", f"{cl['silhouette_by_k'][str(cl['k_chosen'])]:.2f}")
        put("shareSteady", pct(cl["cluster_share"][0]))
        put("shareLateRush", pct(cl["cluster_share"][1]))
    rp, rm = load("recovery_params.json"), load("recovery_models.json")
    if rp:
        for m in ("EXP", "HYP", "QHN", "QHS"):
            mm = rp["models"][m]
            put(f"recIn{m}", mm["identifiable_region"]["pearson_r_disc_inside"])
            put(f"recOut{m}", mm["identifiable_region"]["pearson_r_disc_outside"])
            put(f"recShareIn{m}", pct(mm["identifiable_region"]["share_inside"]))
            disc = [k for k in mm["params"] if k not in ("f", "lam")][0]
            put(f"recFull{m}", mm["params"][disc]["pearson_r_sampling_scale"])
            put(f"recF{m}", mm["params"]["f"]["pearson_r_sampling_scale"])
            put(f"recLam{m}", mm["params"]["lam"]["pearson_r_sampling_scale"])
    if rm:
        put("modelRecAll", pct(rm["share_correct"]))
        put("modelRecIn", pct(rm["inside_region_true_params"]["share_correct"]))
    e2 = load("exp2_summary.json")
    if e2:
        put("nCompared", intc(e2["n_units_compared"]))
        put("nInsufficient", intc(e2["n_units_insufficient_data_lt2_windows"]))
        for m in ("EXP", "HYP", "QHN", "QHS"):
            put(f"win{m}", pct(e2["H2_all_units"]["share"][m]))
            lo, hi = e2["H2_all_units"]["ci95"][m]
            put(f"winCI{m}", f"{100 * lo:.1f}--{100 * hi:.1f}\\,\\%")
            put(f"winIn{m}", pct(e2["H2_secondary_inside_identifiable_region"]["share"][m]))
            put(f"pop{m}", e2["heldout_ll_per_day_population"][m], "{:.3f}")
            put(f"beatsBase{m}", pct(e2["share_units_agent_beats_multinomial_baseline"][m]))
            put(f"region{m}", pct(e2["share_units_full_fit_inside_region_by_model"][m], 1))
        put("popBASE", e2["heldout_ll_per_day_population"]["BASE"], "{:.3f}")
        put("bestAgentBeatsBase", pct(e2["share_units_best_agent_beats_baseline"]))
        put("nInsideHtwo", intc(e2["H2_secondary_inside_identifiable_region"]["n"]))
        put("HtwoVerdict", e2["H2_all_units"]["H2_verdict"])
        put("HtwoVerdictIn", e2["H2_secondary_inside_identifiable_region"]["H2_verdict"])
        put("medianBetaQHN", e2["fitted_param_medians_full"]["QHN"]["disc"])
        put("medianLamQHN", e2["fitted_param_medians_full"]["QHN"]["lam"], "{:.1f}")
        put("medianDeltaEXP", e2["fitted_param_medians_full"]["EXP"]["disc"])
    zs, zv = load("zm_sample.json"), load("zm_validation.json")
    if zs:
        put("zmN", str(zs["n_final"]))
        put("zmR", zs["pearson_r_lnk_mucd"], "{:.3f}")
        put("zmMucd", zs["mucd_mean"], "{:.1f}")
    if zv:
        for k, m in [("HV1_QHN_beta_vs_lnk", "HVone"), ("HV2_HYP_logk_vs_lnk", "HVtwo"),
                     ("HV3a_QHN_beta_vs_MUCD", "HVthreeA"), ("HV3b_HYP_logk_vs_MUCD", "HVthreeB")]:
            r = zv[k]
            put(f"{m}rho", r.get("rho"))
            put(f"{m}n", str(r.get("n")))
            put(f"{m}p", r.get("p_holm", r.get("p_value")), "{:.3f}")
            lo, hi = r.get("ci95", [None, None])
            put(f"{m}ci", f"[{lo:.2f}, {hi:.2f}]" if lo is not None else "??")
        put("zmFMucd", zv["exploratory_all_students"]["QHN_f_vs_MUCD"]["rho"])
        put("zmRefRho", zv["reference_lab_lnk_vs_MUCD"]["rho"])
    e3 = load("exp3_summary.json")
    if e3:
        r = e3["results"]
        put("expThreeModel", e3["model_for_parameters"])
        put("expThreeN", intc(e3["n_units"]))
        put("expThreePos", pct(e3["positive_rate"]))
        for k, m in [("params_logistic", "aucParams"), ("raw_lightgbm", "aucRaw"), ("both_lightgbm", "aucBoth")]:
            put(m, r[k]["auc_mean"], "{:.3f}")
            put(m + "SD", r[k]["auc_sd"], "{:.3f}")
        put("aucRatio", pct(e3["headline_ratio_auc_params_over_blackbox"]))
        put("aucRatioChance", pct(e3["headline_ratio_above_chance"]))
    e4 = load("exp4_summary.json")
    if e4:
        a = e4["all_agents_best_model"]
        for s, w in (("S0", "zero"), ("S1", "one"), ("S2", "two")):
            put(f"compS{w}", pct(a[f"{s}_completion"], 1))
        h = e4["H4a_QHN_inside_beta_lt_1"]
        put("HfourAn", intc(h["n"]))
        put("HfourAone", 100 * h["benefit_S1"], "{:.1f}")
        put("HfourAtwo", 100 * h["benefit_S2"], "{:.1f}")
        put("HfourAverdict", h["verdict"])
        h = e4["H4b_EXP_best"]
        put("HfourBn", intc(h["n"]))
        put("HfourBone", 100 * h["benefit_S1"], "{:.1f}")
        put("HfourBtwo", 100 * h["benefit_S2"], "{:.1f}")
        put("HfourBverdict", h["verdict"])
        h = e4["H4c"]
        put("HfourCone", 100 * h["benefit_S1"]["pooled_diff_QHS_minus_QHN"], "{:.1f}")
        put("HfourCtwo", 100 * h["benefit_S2"]["pooled_diff_QHS_minus_QHN"], "{:.1f}")
        put("HfourCverdict", h["verdict"])
        put("SthreeInterim", pct(1 - e4["S3_self_chosen_QHS"]["share_choosing"]["S0"]))
        o = e4["observational"]
        put("obsRhoRush", o["spearman_window_length_vs_rush_ratio"][0])
        put("obsPRush", o["spearman_window_length_vs_rush_ratio"][1], "{:.3f}")
        put("obsRhoSubmit", o["spearman_window_length_vs_submit_rate"][0])
    hs = load("hierarchical_summary.json")
    if hs:
        for m in ("EXP", "HYP", "QHN", "QHS"):
            put(f"hierMLE{m}", hs["overall"][f"{m}_mle_unit_weighted"], "{:.3f}")
            put(f"hierEB{m}", hs["overall"][f"{m}_eb_unit_weighted"], "{:.3f}")
        put("hierBASE", hs["overall"]["BASE_unit_weighted"], "{:.3f}")
        put("hierBASEEB", hs["overall"]["BASE_EB_unit_weighted"], "{:.3f}")
        wins = sum(1 for mod, v in hs["modules"].items()
                   if max(v[m]["heldout_ll_per_day_eb"] for m in ("EXP", "HYP", "QHN", "QHS")) > v["BASE_EB_heldout_ll_per_day"])
        put("hierWinsMods", str(wins))
        put("hierNmods", str(len(hs["modules"])))
    e5 = load("exp5_summary.json")
    if e5:
        mods = e5["modules"]
        learned = sum(v["heldout_ll_per_day_learned"] for v in mods.values()) / len(mods)
        put("fiveLearned", learned, "{:.3f}")
        for m in ("EXP", "HYP", "QHN", "QHS"):
            put(f"five{m}", sum(v["heldout_ll_per_day_parametric_same_units"][m] for v in mods.values()) / len(mods), "{:.3f}")
        put("fiveNunits", str(e5["n_units_per_module"]))
        put("fiveDone", str(sum(1 for v in mods.values() if v["heldout_ll_per_day_learned"]
                                > max(v["heldout_ll_per_day_parametric_same_units"].values()))))
        put("fiveNmod", str(len(mods)))
    out = path("paper/numbers.tex")
    lines = ["% AUTO-GENERATED by scripts/14_paper_numbers.py from results/ -- do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(MACROS)} macros to {out}")
