"""Step 15: fill the "Key results" section of README.md from results/ (CLAUDE.md §1.1)."""
import json
import re

import polars as pl

from akrasia.config import path


def j(name):
    p = path(f"results/{name}")
    return json.loads(p.read_text()) if p.exists() else None


def pc(x, d=0):
    return f"{100 * x:.{d}f} %"


if __name__ == "__main__":
    L = []
    tc, cl = j("trajectory_counts.json"), j("exp1_clusters.json")
    sh = pl.read_csv(path("results/exp1_last3_share.csv")).filter(pl.col("code_module") == "ALL").row(0, named=True)
    L.append(f"- **Data:** {tc['pairs_final']:,} (student, assessment-window) trajectories from "
             f"{tc['student_presentations_final']:,} student-course registrations ({tc['unique_students_final']:,} students), "
             f"{tc['windows_final']} assessment windows.")
    L.append(f"- **Experiment 1 — last-minute rush:** {pc(sh['share_effort_ratio_of_sums'], 1)} of a window's study effort "
             f"happens in its last 3 days (uniform effort would give {pc(sh['uniform_baseline'], 1)}). Two trajectory "
             f"profiles: {cl['cluster_names'][0]} ({pc(cl['cluster_share'][0])}) and {cl['cluster_names'][1]} "
             f"({pc(cl['cluster_share'][1])}).")
    rp, rm = j("recovery_params.json"), j("recovery_models.json")
    rin = ", ".join(f"{m} {rp['models'][m]['identifiable_region']['pearson_r_disc_inside']:.2f}" for m in rp["models"])
    L.append(f"- **Recovery (simulated agents):** the discount parameter is recoverable only for low-noise agents "
             f"(r inside the identifiable region: {rin}); model recovery {pc(rm['share_correct'])} correct "
             f"(chance 25 %).")
    e2 = j("exp2_summary.json")
    if e2:
        s = e2["H2_all_units"]["share"]
        L.append(f"- **Experiment 2 — best agent (pre-registered H2: QHN most frequent → {e2['H2_all_units']['H2_verdict']}):** "
                 + ", ".join(f"{m} {pc(v)}" for m, v in s.items())
                 + f" of {e2['n_units_compared']:,} students. A per-student constant baseline still predicts held-out days "
                 f"better on average (log-lik/day {e2['heldout_ll_per_day_population']['BASE']:.3f} vs best agent "
                 f"{max(v for k, v in e2['heldout_ll_per_day_population'].items() if k != 'BASE'):.3f}); only "
                 f"{pc(e2['share_units_full_fit_inside_region_by_model']['QHN'], 1)} of QHN fits are in the identifiable region.")
    hs = j("hierarchical_summary.json")
    if hs:
        o = hs["overall"]
        best = max(("EXP", "HYP", "QHN", "QHS"), key=lambda m: o[f"{m}_eb_unit_weighted"])
        wins = sum(1 for v in hs["modules"].values()
                   if max(v[m]["heldout_ll_per_day_eb"] for m in ("EXP", "HYP", "QHN", "QHS")) > v["BASE_EB_heldout_ll_per_day"])
        L.append(f"- **Hierarchical (empirical-Bayes) fits:** shrinking students towards their module's population "
                 f"raises held-out log-lik/day from {o[f'{best}_mle_unit_weighted']:.3f} to {o[f'{best}_eb_unit_weighted']:.3f} "
                 f"({best}); with the same pooling, the constant baseline reaches {o['BASE_EB_unit_weighted']:.3f}. "
                 f"The pooled agents beat the pooled baseline in {wins} of {len(hs['modules'])} modules — a small but real gain.")
    e3 = j("exp3_summary.json")
    if e3:
        r = e3["results"]
        L.append(f"- **Experiment 3 — predicting fail/withdraw before day {e3['cutoff_day']}:** 3 {e3['model_for_parameters']} "
                 f"parameters AUC {r['params_logistic']['auc_mean']:.3f} vs black box {r['raw_lightgbm']['auc_mean']:.3f} "
                 f"({pc(e3['headline_ratio_auc_params_over_blackbox'])} of its AUC).")
    zv, zs = j("zm_validation.json"), j("zm_sample.json")
    if zv:
        h1, h2, h3b = zv["HV1_QHN_beta_vs_lnk"], zv["HV2_HYP_logk_vs_lnk"], zv["HV3b_HYP_logk_vs_MUCD"]
        L.append(f"- **Validation (Zhang & Ma 2024, n = {zs['n_final']} reproduced, r = {zs['pearson_r_lnk_mucd']:.2f}):** "
                 f"task-fitted β vs lab ln k ρ = {h1['rho']:.2f} (p = {h1['p_value']:.2f}), HYP log k vs lab ln k "
                 f"ρ = {h2['rho']:.2f} (p = {h2['p_value']:.2f}) — not significant; HYP log k vs procrastination (MUCD) "
                 f"ρ = {h3b['rho']:.2f} (Holm p = {h3b['p_holm']:.3f}, partly circular).")
    e4 = j("exp4_summary.json")
    if e4:
        a = e4["all_agents_best_model"]
        L.append(f"- **Experiment 4 — interim deadlines (SIMULATION):** completion of calibrated agents "
                 f"{pc(a['S0_completion'], 1)} with one deadline, {pc(a['S1_completion'], 1)} with two, "
                 f"{pc(a['S2_completion'], 1)} with three. H4a {e4['H4a_QHN_inside_beta_lt_1']['verdict']}, "
                 f"H4b {e4['H4b_EXP_best']['verdict']}, H4c {e4['H4c']['verdict']}.")
    e5 = j("exp5_summary.json")
    if e5:
        mods = e5["modules"]
        wins = sum(1 for v in mods.values() if v["heldout_ll_per_day_learned"] > max(v["heldout_ll_per_day_parametric_same_units"].values()))
        L.append(f"- **Experiment 5 — learned discount curve:** beats all four parametric agents on held-out data in "
                 f"{wins} of {len(mods)} modules.")
    txt = path("README.md").read_text()
    new = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                 "<!-- RESULTS:START -->\n" + "\n".join(L) + "\n<!-- RESULTS:END -->", txt, flags=re.S)
    new = re.sub(r"I built [\d,]+ virtual students", f"I built {tc['student_presentations_final']:,} virtual students", new)
    path("README.md").write_text(new)
    print("\n".join(L))
