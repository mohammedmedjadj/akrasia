"""Step 15: fill the "Key results" section of README.md from results/ (CLAUDE.md §1.1). Model v2."""
import json
import re

import numpy as np
import polars as pl

from akrasia.config import path


def j(name):
    p = path(f"results/{name}")
    return json.loads(p.read_text()) if p.exists() else None


def pc(x, d=0):
    return f"{100 * x:.{d}f} %"


def mn(x, d=1):
    return f"{1000 * x:+.{d}f}"


if __name__ == "__main__":
    L = []
    tc, cl = j("trajectory_counts.json"), j("exp1_clusters.json")
    sh = pl.read_csv(path("results/exp1_last3_share.csv")).filter(pl.col("code_module") == "ALL").row(0, named=True)
    rt = j("resource_types_summary.json")
    L.append(f"- **Data:** {tc['pairs_final']:,} (student, assessment-window) trajectories from "
             f"{tc['student_presentations_final']:,} student-course registrations ({tc['unique_students_final']:,} students), "
             f"{tc['windows_final']} assessment windows.")
    L.append(f"- **Experiment 1 — the last-minute rush:** {pc(sh['share_effort_ratio_of_sums'], 1)} of a window's study effort "
             f"happens in its last 3 days (uniform effort would give {pc(sh['uniform_baseline'], 1)}); two profiles, "
             f"{cl['cluster_names'][0]} ({pc(cl['cluster_share'][0])}) and {cl['cluster_names'][1]} ({pc(cl['cluster_share'][1])}); "
             f"a weekly rhythm; near deadlines the share of quiz clicks is ×{rt['ratio_near_over_far']['quiz']:.2f}.")
    rp, rm = j("recovery_params.json"), j("recovery_models.json")
    ebr = {m: next(v for k, v in rp["models"][m]["params"].items() if k not in ("f", "lam", "qh_delta"))["pearson_r_eb_posterior_mean"]
           for m in rp["models"]}
    L.append("- **Identifiability (simulation):** start cost and noise are recoverable, individual discount parameters are not "
             "(EB r: " + ", ".join(f"{m} {v:.2f}" for m, v in ebr.items()) + f"); per-student model recovery is at chance "
             f"({pc(rm['share_correct'])}); population-level comparison recovers HYP/QHN/QHS but not EXP vs HYP, and "
             f"present bias vs exponential discounting is not reliably separable even at the population level "
             f"(`results/population_recovery.json`).")
    e2 = j("exp2_summary.json")
    t, v = e2["tests"], e2["verdicts"]
    L.append(f"- **Experiment 2 — population-level comparison (held-out, empirical Bayes):** the weekly rhythm improves every agent "
             f"(H6 {v['H6']}), a free daily δ improves the β-δ agent by {mn(t['H7_free_delta']['QHN']['diff_ll_per_day'])} millinats/day "
             f"(H7 {v['H7']}); QHN vs EXP {mn(t['H5_QHN_minus_EXP']['diff_ll_per_day'], 2)} (H5 {v['H5']}, but uninformative given recovery); "
             f"an agent without discounting (URG) is far worse ({mn(t['A6_URG_minus_best_discounting']['diff_ll_per_day'])}); the best agent "
             f"beats a pooled constant baseline by {mn(t['best_agent_minus_pooled_baseline']['diff_ll_per_day'])} millinats/day.")
    dd, st = j("data_design.json"), j("subtrunc_summary.json")
    if dd and dd.get("designs"):
        ds = sorted(dd["designs"].items(), key=lambda kv: int(kv[0]))
        six, mx = dict(ds).get("6"), ds[-1]
        L.append(f"- **How much data would be needed? (simulation):** with the OULAD median of 6 assessment windows per student, "
                 f"a present-biased population is detected in {pc(six['QHN_generated']['bootstrap_share_QHN_wins'])} of bootstrap resamples; "
                 f"with {mx[0]} windows in {pc(mx[1]['QHN_generated']['bootstrap_share_QHN_wins'])}. Individual β stays hard to recover "
                 f"(r = {mx[1]['individual_recovery_QHN']['beta']:.2f} at {mx[0]} windows).")
    if st:
        ok = all(st["conclusions_hold"][k] for k in ("URG_worse", "HYP_worse_than_EXP"))
        dsx = j("deadline_stakes.json")
        tail = ""
        if dsx and "dip_pairs_not_submitted_early" in dsx:
            dp = dsx["dip_pairs_not_submitted_early"]
            tail = (f"; the remaining deadline-day dip is a composition effect (pairs not submitted early: "
                    f"{dp['e1']:.2f} the day before vs {dp['e0']:.2f} on the deadline day)")
        L.append(f"- **Robustness (days after an early submission removed, prereg A7):** conclusions "
                 f"{'hold' if ok else 'change'}{tail}.")
    e3 = j("exp3_summary.json")
    r = e3["results"]
    L.append(f"- **Experiment 3 — predicting fail/withdraw before day {e3['cutoff_day']}:** 3 {e3['model_for_parameters']} parameters "
             f"AUC {r['params_logistic']['auc_mean']:.3f} vs black box {r['raw_lightgbm']['auc_mean']:.3f} "
             f"({pc(e3['headline_ratio_auc_params_over_blackbox'])} of its AUC).")
    zv, zs, zr = j("zm_validation.json"), j("zm_sample.json"), j("zm_recovery.json")
    L.append(f"- **Validation (Zhang & Ma 2024, n = {zs['n_final']} reproduced, r = {zs['pearson_r_lnk_mucd']:.2f}):** discount "
             f"parameters are not recoverable from one 110-day trajectory (EB r ≤ "
             f"{max(v['pearson_r_disc_eb_mean'] for v in zr['models'].values()):.2f}), so the pre-registered correlations "
             f"are uninterpretable.")
    e4 = j("exp4_summary.json")
    if e4:
        a = e4["population_best_model_agents"]
        L.append(f"- **Experiment 4 — interim deadlines (SIMULATION, not evidence about people):** completion "
                 f"{pc(a['S0_completion'], 1)} / {pc(a['S1_completion'], 1)} / {pc(a['S2_completion'], 1)} with 1 / 2 / 3 deadlines "
                 f"({e4['population_best_model']} population); H4a {e4['H4a_QHN_beta_lt_1']['verdict']}, "
                 f"H4b {e4['H4b_EXP']['verdict']}, H4c {e4['H4c']['verdict']}.")
    e5 = j("exp5_summary.json")
    if e5:
        mods = e5["modules"]
        key = "heldout_ll_per_day_parametric_eb_same_units"
        if all(key in v for v in mods.values()):
            wins = sum(v["heldout_ll_per_day_learned"] > max(v[key].values()) for v in mods.values())
            wm = sum(v["heldout_ll_per_day_learned"] > max(v["heldout_ll_per_day_parametric_same_units"].values()) for v in mods.values())
            L.append(f"- **Experiment 5 — learned discount curve (exploratory):** beats the hierarchical agents in {wins} of {len(mods)} "
                     f"modules (but per-student maximum-likelihood agents in {wm} of {len(mods)}): no evidence for a better discount shape.")
    ds_, ce, mc, idn, se_ = (j("deadline_stakes.json"), j("ceiling.json"), j("exp4_mechanism.json"),
                             j("identification.json"), j("submission_explore.json"))
    if ds_:
        a = dict(zip(ds_["aligned_on_submission"]["days"], ds_["aligned_on_submission"]["mean_effort"]))
        L.append(f"- **A rush to the submission, not to the deadline:** effort of on-time TMAs peaks on the submission day "
                 f"({a[0]:.2f}) and falls to {a[1]:.2f} the day after; the deadline-day dip comes from students who already "
                 f"submitted. Assessment weight has no effect on effort once window length is controlled.")
    if ce:
        L.append(f"- **How much do the agents explain?** A flexible predictor with the same information beats the best agent by "
                 f"{ce['ceiling_A_minus_agent_millinats']:.0f} millinats/day: the agent captures "
                 f"{pc(ce['share_of_ceiling_A_gain_captured_by_agent'])} of the achievable gain over the pooled baseline.")
    if mc and idn:
        nv = list(mc["share_never_worth_working"]["EXP"].values())
        q = [p_ for p_ in idn["points"] if p_["model"] == "QHN"]
        noisy = [p_["windows_for_se_beta_0.1"] for p_ in q if p_["lam"] == 10.0 and p_["f"] == 0.27]
        precise = [p_["windows_for_se_beta_0.1"] for p_ in q if p_["lam"] == 100.0 and p_["f"] == 0.03]
        median_windows = int(pl.read_parquet(path('data/processed/trajectories.parquet')).group_by(
            'code_module', 'code_presentation', 'id_student').len()['len'].median())
        L.append(f"- **Why present bias is not identified:** {pc(min(nv))}–{pc(max(nv))} of each fitted population would never "
                 f"find working worth its start cost without choice noise; at that precision and start cost the Cramér–Rao "
                 f"bound needs {min(noisy):,.0f}–{max(noisy):,.0f} windows per student to estimate β to ±0.1 "
                 f"({min(precise):.0f}–{max(precise):.0f} for precise, low-cost agents; OULAD median: {median_windows}).")
    vt, gc = j("v3_summary.json"), j("v3_grid_control.json")
    if se_ and vt and gc:
        L.append(f"- **Effort and submission jointly (exploratory, prereg A9):** agents drawn from the effort-only fits, given a "
                 f"submission decision, would submit more than a week early in ≥ "
                 f"{pc(min(r['simulated']['more_than_7_days_early'] for r in se_['runs']))} of windows vs "
                 f"{pc(se_['observed_on_time']['more_than_7_days_early'])} observed. A first agent fitted to effort and submission "
                 f"reproduces submission timing much better (total-variation distance {vt['tv_EXP_median']:.2f} vs "
                 f"{vt['tv_v2_DDD_best']:.2f}) but predicts daily effort worse ({gc['submission_choice_effect_millinats']:.0f} "
                 f"millinats/day beyond a {gc['grid_effect_millinats']:.0f}-millinat grid effect): one value function does not "
                 f"explain both (`docs/model_v3_submission.md`).")
    vb, dr = j("v3b_summary.json"), j("drift.json")
    if vb and vt:
        share = vb["vs_v3_EXP"]["effort"]["diff_ll_per_day"] / -vt["effort_heldout"]["EXP"]["v3_minus_v2"]["diff_ll_per_day"]
        L.append(f"- **Background activity (prereg A10):** days after an early submission look like the first week of a window; "
                 f"modelling part of daily activity as background (median share "
                 f"{float(np.median([v['omega'] for v in vb['medians']['EXP'].values()])):.2f}, estimated on post-submission days) "
                 f"removes {pc(share)} of that effort-prediction loss.")
    pbv, rf, pn = j("present_bias_v3b.json"), j("recovery_v3b_fitted.json"), j("present_bias_nested.json")
    pba = j("present_bias_recovery_all.json")
    if pbv and rf and pn:
        r_ = pbv["real"]
        mb = [x["mean_beta"] for x in pn["beta_by_module"]]
        L.append(f"- **A present-bias signal once submission is modelled (exploratory, prereg A11–A12):** an exponential control "
                 f"with a free effort cost closes {pc(r_['share_of_QHN_EXP_gap_closed_by_EXPc'])} of the β-δ agent's advantage, "
                 f"but the rest survives ({1000 * r_['QHN_minus_EXPc_joint']['diff_ll_per_day']:+.1f} millinats/day; "
                 f"{1000 * pn['QHNc_minus_EXPc_joint']['diff_ll_per_day']:+.1f} with a free cost for both, module mean β "
                 f"{min(mb):.2f}–{max(mb):.2f}); population-level recovery in the fitted regime has "
                 f"{pc(pba['max_false_alarm'] if pba else pbv['recovery_DDD']['EXPc_generated']['share_resamples_QHN_wins'])} "
                 f"false alarms{' in all ' + str(len(pba['modules'])) + ' modules' if pba else ''}"
                 f"{'; real data favour β-δ in ' + str(pba['n_modules_real_QHN_better']) + ' of ' + str(len(pba['modules'])) + ' modules' if pba and 'n_modules_real_QHN_better' in pba else ''}"
                 f", and individual β is "
                 f"recovered at r = {rf['mean']['joint']['beta']:.2f} from effort + submission ({rf['mean']['effort_only']['beta']:.2f} "
                 f"from effort alone). A hypothesis for a confirmatory test on new data, not a finding.")
    sp_, rl_ = j("submission_precision.json"), j("recovery_free_lam_s.json")
    if sp_:
        L.append(f"- **The decisive control (post hoc, prereg A17):** the β-δ advantage above partly came from a fixed auxiliary "
                 f"parameter — with no holding cost, β and the precision of the hand-in decision enter that decision only as a "
                 f"product. With the precision free for both agents, both fit much better (exponential "
                 f"{1000 * sp_['EXP_free_lam_s_gain']['diff_ll_per_day']:+.0f} millinats/day) and the β-δ advantage shrinks to "
                 f"{1000 * sp_['QHNcs_minus_EXPcs_joint']['diff_ll_per_day']:+.1f} millinats/day "
                 f"(95 % CI {1000 * sp_['QHNcs_minus_EXPcs_joint']['ci95'][0]:+.1f} to {1000 * sp_['QHNcs_minus_EXPcs_joint']['ci95'][1]:+.1f}; "
                 f"CI above zero in {sp_['n_modules_joint_ci_above_0']} of 7 modules), "
                 f"{1000 * sp_['QHNcs_minus_EXPcs_effort']['diff_ll_per_day']:+.1f} on effort alone"
                 + (f"; individual β is still recovered (r = {rl_['summary']['joint_beta_r_min']:.2f}–{rl_['summary']['joint_beta_r_max']:.2f})"
                    if rl_ and "summary" in rl_ else "") + ".")
    is_ = j("isila_replication.json")
    if is_ and "prereg_A19" in is_:
        po, vw = is_["pooled"], is_["robustness_viewed_events_only"]["mean_activity"]
        L.append(f"- **Independent replication of the rush to submission (prereg A19):** in the ISILA xAPI logs "
                 f"({is_['n_learners']} learners, {is_['n_courses']} courses, {is_['n_universities']} European universities; "
                 f"Zenodo, CC BY 4.0 — never used to build the models), a learner's other activity averages "
                 f"{po['mean_activity']['0']:.1f} events on a submission day vs {po['mean_activity']['-1']:.1f} the day before "
                 f"and {po['mean_activity']['1']:.1f} the day after (page views only: {vw['0']:.1f} vs {vw['-1']:.1f} and "
                 f"{vw['1']:.1f}). Descriptive only: the dataset has no deadlines, so no agent is fitted.")
    so_ = j("sophistication.json")
    if so_ and "prereg_A20" in so_:
        d20, n20 = so_["QHS_minus_QHNsoft"]["joint"], so_["QHNsoft_minus_EXPsoft"]["joint"]
        L.append(f"- **Naive rather than sophisticated (prereg A20):** a sophisticated β-δ agent — one that plans with the choices "
                 f"its present-biased future selves will actually make — can be told apart from a naive one in simulation "
                 f"({so_['prereg_A20']['A20_1_n_informative_modules']} of 7 modules) and fits the students worse "
                 f"({1000 * d20['diff_ll_per_day']:+.1f} millinats/day, 95 % CI {1000 * d20['ci95'][0]:+.1f} to "
                 f"{1000 * d20['ci95'][1]:+.1f}; label by the pre-set rule: {so_['prereg_A20']['A20_2_pooled_label']}). Under this "
                 f"noise-aware planning the naive present-biased agent still beats the exponential one "
                 f"({1000 * n20['diff_ll_per_day']:+.1f}).")
    og_ = j("offgrid_false_alarm.json")
    if sp_ and "A18_2" in sp_ and og_ and "prereg_A18_1" in og_:
        w = sp_["A18_2"]
        L.append(f"- **Grid-range control (post hoc, prereg A18, found in a code audit):** for today's effort a β-δ agent is an "
                 f"exponential agent with costs divided by β, so its parameter grid reached values the exponential grid did "
                 f"not contain. With an exponential truth off the grid, β-δ falsely 'wins' by at most "
                 f"{1000 * og_['max_false_advantage_per_day']:+.1f} millinats/day; against an exponential agent on a grid three "
                 f"times larger the real advantage is {1000 * w['QHNcs_minus_EXPw_joint']['diff_ll_per_day']:+.1f} "
                 f"(95 % CI {1000 * w['QHNcs_minus_EXPw_joint']['ci95'][0]:+.1f} to {1000 * w['QHNcs_minus_EXPw_joint']['ci95'][1]:+.1f}; "
                 f"{w['n_modules_ci_above_0']} of 7 modules). The claim is kept by the rule written beforehand; this is the "
                 f"number to quote.")
    if dr:
        L.append(f"- **Procrastination grows over a course:** from a student's first to last assessment window the share of active "
                 f"days falls from {dr['first_vs_last']['act'][0]:.2f} to {dr['first_vs_last']['act'][1]:.2f} and the rush ratio "
                 f"rises from {dr['first_vs_last']['rush'][0]:.1f} to {dr['first_vs_last']['rush'][1]:.1f}.")
    # ---- headline summary (session 5): the argument of the paper in five points ----
    S = []
    pc2 = j("present_bias_controls.json")
    hb_wide = all(path(f"results/hb_{k}_wide.json").exists() for k in ("main", "supp", "bootstrap"))   # A18.3, complete runs only
    hbm, hbs, hbb = (j(f"hb_{k}_wide.json" if hb_wide else f"hb_{k}.json") for k in ("main", "supp", "bootstrap"))
    if ds_:
        a = dict(zip(ds_["aligned_on_submission"]["days"], ds_["aligned_on_submission"]["mean_effort"]))
        S.append(f"1. **The last-minute rush is a rush to the submission.** Effort peaks on the day work is handed in "
                 f"({a[0]:.2f} vs {a[1]:.2f} the day after), not on the deadline"
                 + (f"; the same holds in a randomized experiment ("
                    f"{dict(zip(hbm['aligned_on_task_submission_NoDeadlines']['days'], hbm['aligned_on_task_submission_NoDeadlines']['mean_pages']))[0]:.1f} "
                    f"pages on the hand-in day)" if hbm else "") + ".")
    if mc and idn:
        S.append(f"2. **From daily effort alone, individual present bias is not identifiable**: the fitted agents act in a "
                 f"noise-dominated regime and a Cramér–Rao bound needs {min(noisy):,.0f}–{max(noisy):,.0f} windows per student "
                 f"(OULAD median: {median_windows}).")
    rl_, sp_, fc_ = j("recovery_free_lam_s.json"), j("submission_precision.json"), j("free_lam_s_controls.json")
    if rl_ and "summary" in rl_:
        sm = rl_["summary"]
        S.append(f"3. **Modelling the decision to submit changes this**: agents that choose effort *and* hand-in day, with "
                 f"background study, are placed by the data in a planning regime where individual β is recovered in simulation "
                 f"(r = {sm['joint_beta_r_min']:.2f}–{sm['joint_beta_r_max']:.2f} across modules; "
                 f"{sm['effort_beta_r_min']:.2f}–{sm['effort_beta_r_max']:.2f} from effort alone in that regime).")
    elif rf and "summary" in rf:
        jb = rf["summary"]["joint_beta_r"].values()
        S.append(f"3. **Modelling the decision to submit changes this**: agents that choose effort *and* hand-in day, with "
                 f"background study, recover individual β in simulation (r = {min(jb):.2f}–{max(jb):.2f} across modules).")
    if sp_ and fc_ and "A17_4" in fc_:
        a4 = fc_["A17_4"]
        form = ""
        if "A17_8" in fc_:
            f8 = fc_["A17_8"]["form"]
            form = {"beta-delta": "; with equal numbers of parameters the β-δ form fits better than the hyperbolic one",
                    "hyperbolic": "; with equal numbers of parameters the hyperbolic form fits better than β-δ",
                    "undetermined": "; with equal numbers of parameters the data do not separate β-δ from hyperbolic"}[f8]
        prim = sp_["A18_2"]["QHNcs_minus_EXPw_joint"] if "A18_2" in sp_ else sp_["QHNcs_minus_EXPcs_joint"]
        npos = sp_["A18_2"]["n_modules_ci_above_0"] if "A18_2" in sp_ else sp_["n_modules_joint_ci_above_0"]
        wide = " and the exponential agent given a wider parameter grid (A18)" if "A18_2" in sp_ else ""
        S.append(f"4. **Decreasing impatience beats exponential discounting — by less than first estimated.** Fixing the precision "
                 f"of the hand-in decision had inflated the advantage. With every scale parameter free{wide}, β-δ wins by "
                 f"{1000 * prim['diff_ll_per_day']:+.1f} millinats/day (95 % CI {1000 * prim['ci95'][0]:+.1f} to "
                 f"{1000 * prim['ci95'][1]:+.1f}; CI above zero in "
                 f"{npos} of 7 modules, no false alarm in simulation on the grid) and hyperbolic by "
                 f"{1000 * a4['HYPcs_minus_EXPcs_joint']['diff_ll_per_day']:+.1f}{form}. Exploratory: every check was pre-registered, "
                 f"but on the data that motivated it.")
    elif pc2 and pn:
        a2 = pc2["A13_2"]
        S.append(f"4. **Decreasing impatience beats exponential discounting** once the cost scale is free (hyperbolic "
                 f"{1000 * a2['HYPc_minus_EXPc_joint']['diff_ll_per_day']:+.1f}, β-δ {1000 * pn['QHNc_minus_EXPc_joint']['diff_ll_per_day']:+.1f} "
                 f"millinats/day), with no false alarm in recovery — present bias in the broad sense, not one functional form "
                 f"(exploratory; checks pre-registered).")
    if hbm and hbs and hbb:
        S.append(f"5. **External randomized test (Hyndman & Bisin 2026 data):** agents fitted to the single-deadline group predict "
                 f"the imposed-deadline group; the present-biased population predicts the observed effects better (more missed "
                 f"deadlines, no gain in work) in both studies. Its out-of-sample likelihood is higher in the Main Study "
                 f"({1000 * hbm['primary']['QHN_minus_EXP_per_day']:+.0f} millinats/day, calibrated p = {hbb['studies']['main']['p_value']:.3f}) "
                 f"but not in the Supplemental Study ({1000 * hbs['primary']['QHN_minus_EXP_per_day']:+.0f}, p = {hbb['studies']['supp']['p_value']:.3f})"
                 + ("; with the first, narrower exponential grid the pattern across studies was the reverse, so this test is not "
                    "robust at about 40 participants per group (prereg A18.3)." if hb_wide else "."))
    if S:
        L = ["### The argument in five points", *S, "", "### Details (all generated from `results/`)", *L]
    txt = path("README.md").read_text()
    new = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                 "<!-- RESULTS:START -->\n" + "\n".join(L) + "\n<!-- RESULTS:END -->", txt, flags=re.DOTALL)
    new = re.sub(r"I built [\d,]+ virtual students", f"I built {tc['student_presentations_final']:,} virtual students", new)
    path("README.md").write_text(new)
    print("\n".join(L))
