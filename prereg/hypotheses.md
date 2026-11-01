# Pre-registered hypotheses — Akrasia

Written on 2026-11-01, **before** downloading or looking at the Zhang & Ma (2024) data and **before**
any model has been fitted to real data (OULAD) or any intervention has been simulated on real fits.
The git commit timestamp of this file is the record (CLAUDE.md §1.7). Any later change to this file
will be a new, dated commit listed in the "Amendments" section at the bottom; the original text stays
in git history.

What has been seen at the time of writing: OULAD raw counts, the OULAD effort trajectories and the
descriptive Experiment 1 results (mean effort by days-to-deadline; two trajectory clusters, "steady"
64 % and "late rush" 36 %). No model has been implemented or fitted yet.

Known prior result (from the literature check, `docs/literature_check.md`): Chebolu, Zhang, Ma &
Dayan (2026, PsyArXiv) report that discount factors inferred from the Zhang & Ma trajectories with a
reinforcement-learning model correlate with the lab discount rate. Our validation hypotheses are
therefore informed by that result; their value is to test *our* model family, not to be a first
discovery.

## Common definitions

- Models (CLAUDE.md §6): EXP (δ, c, λ), HYP (k, c, λ), QHN (β, c, λ; δ = 1), QHS (β, c, λ; δ = 1).
- Fitting: grid maximum likelihood on precomputed policy tables, then optional local refinement
  (§6.4). Parameters are fitted per student-presentation (§6.6).
- **Prerequisite.** None of the hypotheses below is tested unless parameter recovery (r ≥ 0.7 for the
  discount parameter and c, §6.5) holds for the parameters involved. If a parameter is not
  recoverable, the hypotheses using it are reported as "not testable", not as failed or supported.
- Bootstrap: 10,000 resamples of students (seed fixed in config), percentile 95 % CI.
- α = 0.05.

## H2 — Which model fits best (Experiment 2, OULAD, measured)

**H2. QHN (naive β-δ) is the best-fitting model for the largest share of students.**

- Unit: student-presentations with ≥ 2 assessment windows. Odd-indexed windows (1st, 3rd, …) are used
  for fitting, even-indexed ones (2nd, 4th, …) for testing.
- "Best model" for a student = highest held-out mean log-likelihood per day among the four models
  (ties, i.e. differences < 1e-9, are split equally).
- Test: compute the share of students won by each model. H2 is **supported** if the 95 % bootstrap
  CI of [share(QHN) − max share among EXP, HYP, QHS] lies entirely above 0; **contradicted** if the CI
  of [share(QHN) − share(M)] lies entirely below 0 for some model M; otherwise **inconclusive**.
- Secondary (reported, not part of the decision): population held-out log-likelihood totals, BIC on
  full data, per-module shares, and the model-recovery confusion matrix to show how often each model
  wins when it is the true model.

## H4 — Interim deadlines (Experiment 4, **simulation**)

These are hypotheses about the behaviour of calibrated *simulated agents*, not about humans.
Whatever the outcome, results will be described as simulation results and never as evidence that
interim deadlines work (or not) on people (CLAUDE.md §1.3).

Scenarios (all with the same total task and reward, H = 35): S0 one deadline; S1 two evenly spaced
deadlines (reward 50/50, each requiring half the work); S2 three evenly spaced deadlines.
Outcome: probability of reaching ≥ 80 % of the maximum reward (completion), averaged over simulated
runs for each agent. Benefit = completion(S1 or S2) − completion(S0), in percentage points (pp).

- **H4a.** For agents fitted with QHN whose β < 1 (present-biased), interim deadlines raise
  completion: mean benefit > 0 for both S1 and S2 (95 % bootstrap CI over agents above 0).
- **H4b.** For agents best fitted by EXP, interim deadlines give little or no benefit: mean benefit
  < 2 pp (upper bound of the 95 % CI below 2 pp) for S1 and S2.
- **H4c.** At matched β, the benefit is smaller for sophisticated agents (QHS) than for naive agents
  (QHN): in each β quintile, mean benefit(QHS) < mean benefit(QHN); tested on the pooled
  quintile-stratified difference (95 % CI below 0).
- Sensitivity analysis reported alongside: QHN parameters for all agents.

## HV — External validation on Zhang & Ma (2024) (measured)

Sample: the paper's main-analysis sample, reproduced from their data and exclusion code
(target n = 84). If our reproduction does not give exactly 84, we will report the difference, use the
closest reproduction, and say so. Environment adapted as in CLAUDE.md §7 (H = 109 days, action =
units completed that day ∈ {0, 1, 2, 3+}, 14 units). Lab measure: `DiscountRate_lnk` (ln k).
Procrastination measure: Mean Unit Completion Day (MUCD), as defined in the paper.

All correlations are Spearman ρ, with 95 % bootstrap CIs, one-sided tests in the stated direction.

- **HV1.** Fitted QHN β correlates **negatively** with lab ln k (more present bias in the task ↔ more
  impatient in the lab).
- **HV2.** Fitted HYP k correlates **positively** with lab ln k.
- **HV3.** Fitted parameters correlate with MUCD in the procrastination direction: (a) QHN β
  **negatively** with MUCD; (b) HYP log k **positively** with MUCD. Holm correction over (a) and (b).
- Comparison: our ρ values will be shown next to the paper's reported r = 0.28 between lab k and
  MUCD, and we will report our own reproduction of that correlation on the same sample.

## Exploratory (not pre-registered as confirmatory)

Everything else — EXP δ correlations, per-module differences, Experiment 3 (prediction of
withdrawal/failure), Experiment 5 (learned discount function), self-chosen deadlines (S3), optimal
schedules — is exploratory and will be labelled as such.

## Amendments

### A1 — 2026-11-01, after the simulation recovery study, before fitting any real data

The recovery study (`results/recovery_params.json`, `results/recovery_models.json`) shows that the
discount parameter is recoverable only when the fitted λ ≥ 100 and 0.001 ≤ fitted c ≤ 0.03
("identifiable region", `configs/models.yaml`); EXP δ stays below the 0.7 target even there.
Consequences, fixed before any real-data fit:

1. **HV1–HV3** are tested on Zhang & Ma students whose fitted (c, λ) for the model in question lie
   in the identifiable region. If fewer than 20 students qualify, the hypothesis is reported as
   "not testable" and the all-student correlation is reported as exploratory.
2. **H4a, H4c** (β-dependent) use agents inside the region for the β-quintile analyses; all agents
   are shown as a sensitivity analysis. H4b does not use the δ value, only the EXP label.
3. **H2** is tested as pre-registered on all students; because per-student model recovery is only
   29 % (43 % inside the region), we add as secondary analyses (i) the same test restricted to
   students inside the region of their winning model and (ii) the population-level held-out
   log-likelihood totals per model.

### A2 — 2026-11-01, model change after a diagnostic fit, before fitting all real data

A diagnostic fit of the original agents on one OULAD module (AAA) — done only to check model
adequacy — showed they predicted worse than a per-student multinomial baseline. We looked at:
held-out log-likelihood per day vs the baseline, the share of students at grid boundaries and the
median fitted c, f, λ. We did not look at model winners or at any quantity used in H2, H4 or HV.
Changes (DECISIONS.md D-022, D-023):

1. All four agents get a fixed cost of starting work, f·[e > 0]; the quadratic cost c is fixed
   at 0.003. Free parameters per model: discount (δ, k or β), f, λ.
2. The identifiable region of A1 is replaced by: fitted λ ≥ 100 (recovery r ≥ 0.7 for every
   discount parameter there). A1's rules apply with this new region.
3. Experiment 2 also reports the per-student multinomial baseline (3 free parameters) as a
   reference; H2 itself still compares the four agents only.

### A3 — 2026-11-01, grid widened after boundary pile-ups (before any hypothesis test)

The first full fit with the A2 model put about half of the fitted parameters on a grid edge, so
the grid was widened (DECISIONS.md D-024) and recovery was rerun. The identifiable region of A1/A2
becomes: fitted λ ≥ 100 and 0.003 ≤ fitted f ≤ 0.3. Model winners of that first fit were printed
by the analysis script (QHN was not the most frequent winner) and the HV1–HV3 tests had been run
once on v3 fits (all non-significant: HV1 ρ = −0.17, HV2 ρ = 0.09, HV3a ρ = 0.07, HV3b ρ = 0.16;
that output was not committed). This is disclosed here. No test of H4 had been run. All
hypotheses are reported on the v4 fits.
