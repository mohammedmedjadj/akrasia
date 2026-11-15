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

### A4 — 2026-11-01, model v2 (before any v2 fit to real data)

**Context, stated honestly.** Model v2 was designed *after* seeing the v1 results (H2 contradicted;
posterior predictive check showing that β-δ agents with δ = 1 can only jump on the deadline day and
that no agent reproduces the weekly cycle). Tests below are confirmatory for v2 but run on the same
OULAD data that motivated the changes; they are weaker than tests on new data, and the paper will
say so.

**Model v2** (DECISIONS.md D-038–D-040):
1. QHN and QHS get a free long-run daily factor δ (D(0) = 1, D(s ≥ 1) = β δ^s), grid of 8 values
   in [0.5, 1]. EXP and HYP are unchanged. Parameters: EXP (δ, f, λ), HYP (k, f, λ), QHN/QHS
   (β, δ, f, λ); c fixed at 0.003.
2. All four agents get the same weekday logit bias for working, b(τ mod 7), estimated per module
   from fitting windows on days τ ≥ 7 (`src/akrasia/weekday.py`), not fitted per student.
3. Primary estimator: empirical-Bayes hierarchical model (non-parametric module-level population
   distribution on the grid, EM). Held-out score = posterior predictive log-likelihood of the test
   windows given the fit windows, with the population distribution estimated on fit windows only.
   Grid MLE is reported as secondary.
4. Recovery (parameter and model, OULAD environment and Zhang & Ma environment) is re-run on v2
   before any real-data fit; the discount parameters are interpreted from EB posterior means; if
   EB-posterior-mean recovery of a discount parameter is r < 0.7, it is reported as not recoverable.

**Hypotheses (v2).**
- **H2-v2.** With EB held-out scores, QHN wins for the largest share of students (same decision rule
  as H2).
- **H5.** Present bias matters out of sample: population EB held-out log-likelihood per day of QHN
  exceeds that of EXP (which QHN nests at β = 1); paired bootstrap over students, 95 % CI > 0.
- **H6.** The weekday bias improves held-out prediction: for every model, EB held-out log-likelihood
  with the bias exceeds the same model without it (paired bootstrap 95 % CI > 0). Ablation fit
  without bias.
- **H7.** A free δ improves the β-δ agents: QHN (free δ) exceeds QHN with δ fixed at 1 (both with the
  weekday bias), paired bootstrap 95 % CI > 0. Ablation fit with δ = 1.
- **HV1–HV3** are re-tested with v2 agents on Zhang & Ma (no weekday bias there; EB posterior means
  over the 84 students; one-sided Spearman as before; Holm over HV3a/b). The v1 identifiable-region
  restriction is replaced by the EB posterior means (point 4); region-restricted results are reported
  as secondary.
- **H4a–c** are re-run in simulation with v2 parameters (EB posterior means), same scenarios and
  decision rules as in the original pre-registration.

### A5 — 2026-11-01, after the v2 recovery study, before any v2 fit to real data

v2 recovery (`results/recovery_params.json`, `results/recovery_models.json`; simulated agents drawn
uniformly from the grid interior, module DDD, 6 windows each):

- Per-student discount parameters are **not recoverable** (EB posterior-mean r: EXP δ 0.55, HYP k
  0.67, QHN β 0.37 and δ 0.15, QHS β 0.34 and δ 0.11; f ≈ 0.91–0.94 and λ ≈ 0.82–0.85 are). As
  pre-registered in A4 (point 4), they are reported as not recoverable; individual β/δ/k values are
  not interpreted.
- Per-student model recovery is at chance (MLE 26 %, EB 18 %), so per-student winner shares
  (H2-v2) are **not interpretable**; they are reported for completeness only and H2-v2 is declared
  "not testable".
- Population-level model recovery works for three of four models: with EB held-out log-likelihood
  summed over 1,000 simulated students, the generating model wins in 84 % (HYP), 88 % (QHN) and
  87 % (QHS) of bootstrap resamples; EXP-generated populations are attributed to HYP (39 % correct).

Consequences, fixed before fitting real data:
1. **Primary model comparison is population-level**: EB held-out log-likelihood per day summed over
   students, per model, overall and per module, with paired bootstrap CIs over students. H5, H6 and
   H7 (already population-level) are the confirmatory tests. An EXP-vs-HYP difference is not
   interpreted (they are not distinguishable in recovery).
2. **Parameters are interpreted at the population level** (module-level EB distributions, e.g. the
   share of students with β < 1 and the median β), with a post-fit check that simulates students
   from the fitted population distributions and verifies that EB recovers those distributions.
3. HV1–HV3 (Zhang & Ma) still use per-student EB posterior means, as pre-registered, but a separate
   recovery in the Zhang & Ma environment is run first; if it fails (r < 0.7), HV results are
   reported as uninterpretable.
4. H4a–c (simulation) use the fitted population distributions (agents sampled from them), not
   per-student point estimates.

### A6 — 2026-11-01, fifth competitor (CLAUDE.md §10), before fitting it to real data

**URG — urgency without discounting**, in the spirit of Jagga, Srinivasan & Srivastava (2021,
"Modeling procrastination as rational metareasoning about task effort"; title and authors verified
from the PDF, venue not verified). The agent does not discount (undiscounted naive planner, δ = 1,
same costs, reward and weekday bias as the other agents); procrastination arises because choices
are indecisive far from the deadline and become decisive as it approaches: inverse temperature
λ·g(τ), g(τ) = 1 + u/(1 + τ). Free parameters: u (urgency), f, λ (3, like EXP and HYP).

- Recovery (parameter + population-level comparison with EXP) is run first; u is interpreted only
  if its EB recovery r ≥ 0.7.
- **Comparison (no directional hypothesis):** population EB held-out log-likelihood per day of URG
  vs the best discounting agent, paired bootstrap 95 % CI. If URG is at least as good, discounting
  is not needed to explain the last-minute rush in these data; if worse, it is.

### A7 — 2026-11-02, submission-aware robustness analysis (before fitting it)

48 % of submitted assessments are handed in before the deadline day; after submission the student
no longer decides about that assessment, so post-submission days are not choices the agents model.
**Robustness variant "subtrunc":** for pairs submitted before the deadline, days after the submission
day are removed from the likelihood (the submission day itself is kept; states keep their true τ);
pairs submitted before their window starts are dropped (counted). Same models (EXP, HYP, QHN, QHS,
URG), same grid, weekday bias and EB estimator as v2 main. This is a sensitivity analysis, not a new
confirmatory test. We will report whether the v2 conclusions hold: (i) URG worse than the best
discounting agent; (ii) the ranking EXP ≈ QHN ≈ QHS > HYP; (iii) whether the observed deadline-day dip
shrinks once post-submission days are removed. No new hypothesis about present bias is tested
(not identifiable, A5).

### A8 — 2026-11-09, session-4 analyses (written before running them on real data)

Context: an audit run of the Experiment 4 simulator (no real-data fit involved) showed that interim
deadlines raise the reward of low-noise present-biased agents and lower it for noisy agents. The
analyses below are **exploratory** unless marked confirmatory; predictions are written now so that
they can be checked.

1. **Exp 4 mechanism (simulation).** Sweep β × λ (QHN, δ = 1, f at the population median).
   Prediction: the S2 − S0 change in mean reward is positive for β < 1 at high λ, and negative at low
   λ for every β including β = 1 (a split penalty that does not depend on present bias).
2. **Split-half reliability (real data).** EB posterior means computed separately from odd and even
   windows (population distribution from all windows of the module), Pearson r across students with
   ≥ 4 windows, per module and model (EXP, QHN). Predictions: reliability of log f and log λ ≥ 0.5;
   reliability of the discount parameter (δ for EXP, β for QHN) lower than that of f and λ in every
   module; observed reliabilities close to the model-implied reliabilities obtained by simulating
   students from the fitted population with the same window structure (|difference| < 0.15). A
   larger gap would indicate misspecification (e.g. parameters that drift between windows).
3. **Identification geometry (simulation/analytic).** Expected Fisher information of (β, δ, f, λ)
   for QHN at representative population values. Prediction: the β direction has the smallest
   information and is strongly correlated with δ and/or f (|r| > 0.7 in the inverse information).
4. **Deadline-day term (new fit variant "dday").** A module-level logit term d added to working on
   the deadline day (τ = 0), on top of the weekday bias, chosen per module by maximising the EB
   marginal likelihood of the fit windows under EXP on a grid of d values, then held fixed for all
   five agents (like κ and the weekday bias). Predictions: (i) the chosen d is negative in every
   module; (ii) held-out EB log-likelihood improves for every agent; (iii) the v2 conclusions hold:
   URG worse than the best discounting agent, HYP worse than EXP, QHN − EXP not interpreted.
5. **Stakes (descriptive).** Within modules whose assessments differ in weight, Spearman correlation
   between assessment weight and total window effort across windows, averaged per window over
   students. Prediction: positive. Weight-0 assessments (all of GGG; some BBB TMAs) still show a
   last-minute rush (share of effort in the last 3 days above the uniform share).
6. **Predictive ceiling.** A gradient-boosting model of the daily effort level (features: τ, weekday
   class, cumulative effort relative to κ, student summaries from the fit windows only) evaluated on
   the test windows, log-likelihood per day. Expectation (not a test): it beats the best agent by
   more than the best agent beats the pooled constant baseline.

### A9 — 2026-11-09, model v3 candidate (agents that choose when to submit), before fitting it to real data

Model: `src/akrasia/stopping.py`, design `docs/model_v3_submission.md`, grids `configs/models_v3.yaml`
(EXP: δ, f, λ, h, λ_s; QHN: β, δ, f, λ, h, λ_s; c fixed; naive "max" planning; weekday bias of v2).
Observed days as in A7 (up to and including an on-time submission; late or missing submissions are
censored at the deadline day). EB estimator as v2 (odd windows fit, even windows test).

Recovery (`results/recovery_v3.json`, uniform interior prior, 6 windows, DDD): EXP r = 0.54 (δ), 0.58
(f), 0.73 (λ), 0.25 (h), ≈ 0 (λ_s); QHN β r = 0.07. Individual parameters are therefore NOT interpreted;
the fit is a model check at the population level.

Predictions (exploratory, population level):
1. The joint fit moves the population towards planning agents: the share of population mass for which a
   noiseless agent never finds working worth its start cost is lower than in v2 (40–69 %) in at least
   5 of 7 modules.
2. Students simulated from the v3 fitted populations reproduce the observed timing of on-time
   submissions much better than v2 populations given a submission rule (total-variation distance over
   the four timing bins below 0.3, vs ≥ 0.88 for v2 in `results/submission_explore.json`).
3. Held-out effort prediction (effort-only marginal of v3 vs v2 subtrunc fits, same days): no
   directional prediction (v3 has coarser grids).
4. Population-level QHN vs EXP comparison is reported but not interpreted (recovery).

### A10 — 2026-11-09, v3 + background activity (before implementing and fitting it)

Observation motivating it (descriptive, post-submission days of TMAs submitted ≥ 3 days early): the
distribution of daily effort levels after a student has submitted is close to that of the first week
of the window (e.g. DDD inactive share 0.61 after vs 0.54 early; GGG 0.83 vs 0.84). Much early-window
activity is therefore background study not tied to the current assessment, which the v2/v3 agents must
explain by choice noise.

Model "v3b": the v3 agent (effort + submission) plus a background process. Each day the observed effort
level comes, with probability ω, from a module-level background distribution p_b(level | τ mod 7)
estimated on the post-submission days of the FIT windows (no free parameters), and otherwise from the
agent's effort choice; the submission decision is the agent's, given the observed level. ω is a free
per-student parameter on a grid {0, 0.25, 0.5, 0.75, 0.9}. To keep tables of the same size, λ_s is fixed
at 3,000 (the v3 fits sat at that edge) and h ∈ {0, 0.0003, 0.003}. EXP and QHN; same days and EB
estimator as A9. Recovery of ω (EXP, uniform prior) is run before the real fit.

Predictions (exploratory, population level):
1. The tension of A9 shrinks: held-out effort log-likelihood of v3b is at least 40 millinats/day better
   than v3 (EXP), on the same days.
2. Submission timing stays as good as v3 (median total-variation distance ≤ 0.40).
3. The fitted population mass at ω ≥ 0.5 is above one half in at least 5 of 7 modules.

### A11 — 2026-11-09, control for the v3b QHN advantage (written after seeing it, before the control)

Seen (exploratory): in v3b, QHN beats EXP on held-out joint log-likelihood by about 82 millinats/day and
on effort by about 11, with fitted mean β ≈ 0.3 in every module. Suspected artefact: c (quadratic effort
cost) is fixed, and β < 1 scales all future value relative to the immediate effort cost — a free
reward-to-cost scale that EXP lacks. Scaling the reward is equivalent to freeing c (f and λ are free).

Control "EXPc": the v3b EXP agent with c free on a grid (same number of free parameters as QHN). Then a
population-level model recovery in the fitted regime (DDD): simulate students from the fitted EXPc and
QHN populations, fit both, compare held-out joint log-likelihood summed over students.

Decision rule (fixed now): present bias is reported as supported at the population level under v3b only
if (i) QHN beats EXPc on held-out joint log-likelihood with a paired-bootstrap 95 % CI excluding 0, and
(ii) in the recovery, EXPc-generated populations are attributed to EXPc (not QHN) in ≥ 90 % of bootstrap
resamples. Otherwise the QHN advantage is attributed to the cost scale (or reported as unresolved).
Prediction: EXPc closes at least half of the QHN − EXP gap.

### A12 — 2026-11-09, nested robustness for A11 (before running it)

"QHNc": the v3b naive β-δ agent with c also free (c ∈ {0.001, 0.003, 0.01}; coarser β, δ, f, λ, h, ω axes,
`configs/models_v3bc_qhn.yaml`). If the A11 result reflects present bias rather than the cost scale, then
(i) the population mean of the EB posterior mean of β stays below 0.9 in at least 5 of 7 modules, and
(ii) QHNc beats EXPc on held-out joint log-likelihood (paired-bootstrap CI excluding 0).

Note added 2026-11-09 (after A12): the A9 recovery numbers quoted above for EXP (δ 0.54, λ_s ≈ 0) came from
a run made before the recovery sampler was corrected for short grid axes (the λ_s axis has 3 values and was
held at its middle value). The clean-clone re-run with the corrected sampler gives EXP δ 0.47 (0.48 from
effort only), f 0.59, λ 0.72, h 0.24, λ_s 0.62; QHN unchanged (β 0.07). `results/recovery_v3.json` now
holds the re-run.

### A13 — 2026-11-09 (session 5), before any of the analyses below is run

Goal: test the exploratory v3b present-bias signal (A11–A12) as severely as OULAD allows, and use the
joint model for what the project is for (individual differences, prediction, interventions). Model,
grids, background estimation and controls are FROZEN as in A10–A12 (`configs/models_v3b.yaml`,
`models_v3bc.yaml`); no change is made after seeing the results below.

1. **Individual recovery in every module** (fitted v3b QHN population of each module, 6 windows,
   effort + submission vs effort only). Prediction: β r ≥ 0.6 in at least 5 of 7 modules, and the joint
   r exceeds the effort-only r in all 7. Individual β is used in analyses 4–5 only in modules where
   joint r ≥ 0.6.
2. **Is it present bias or any decreasing impatience?** New control HYPc: naive hyperbolic agent
   (D(s) = 1/(1+ks)) with submission choice, background and a free cost c, same grid sizes as EXPc.
   Predictions: HYPc beats EXPc on held-out joint log-likelihood (CI excluding 0). No directional
   prediction for QHN vs HYPc; if HYPc ≥ QHN, the paper claims "decreasing impatience", not β-δ
   specifically.
3. **Internal cross-cohort replication** (not independent: these data informed the model). QHN (v3b
   grid) and EXPc are refitted from scratch separately on the 2013 presentations and on the 2014
   presentations (separate EB populations per module and cohort). Predictions: QHN − EXPc > 0 with a CI
   excluding 0 in each cohort (pooled over modules), and positive in at least 10 of the 13 module-cohorts
   (CCC has no 2013 presentation).
4. **Predictive validity** (Experiment 3 protocol: windows ending before day 100, students registered at
   day 100, GroupKFold by presentation). The v3b QHN EB parameters (β, δ, f, λ, ω) fitted on pre-cutoff
   windows are added to the v2 three-parameter logistic model. Predictions: ROC AUC improves (paired over
   folds, mean gain > 0.005), and the standardised logistic coefficient of β is negative (more present
   bias, more failure/withdrawal). No prediction for adding them to the black box.
5. **Interim deadlines in the planning regime** (Experiment 4 with agents drawn from the v3b fitted QHN
   populations, each segment with its own submission; same task split as Experiment 4). Predictions:
   three evenly spaced deadlines raise mean final reward in at least 5 of 7 modules, and the benefit is
   larger for more present-biased agents (Spearman ρ(β, benefit) < 0 pooled over modules). SIMULATION —
   not evidence about people.

### A14 — 2026-11-09 (session 5), external test on a randomized deadline experiment, written before any comparison between conditions

Data: Hyndman & Bisin (2026) replication of Ariely & Wertenbroch (2002) Study 2 (ResearchBox 3063,
CC BY 4.0, DOI 10.5281/zenodo.19901824). Participants were randomized to evenly spaced experimenter
deadlines (Exogenous), self-chosen deadlines (Endogenous) or one end deadline (NoDeadlines) for three
proofreading tasks (about 8–9 pages each); $0.20 per correctly found error, $2 per day late per task.
Main Study (2025, two sessions, N = 195) is primary; the Supplemental Study (2024, two sessions) is a
replication sample. Seen before writing this: file structure, the pooled (all conditions) distribution of
pages per active day (1–15+, spikes at a whole task), at most 3 days of late work, 21-day horizon. No
outcome has been compared between conditions.

Data construction: days are indexed by τ = floor((session end − t) / 24 h) (τ = 0: last 24 h before the
end; negative τ: late days, at most L = 4). Daily effort = number of pages submitted that day (page-level
timestamps); a participant's sequence runs from the session's first day until all three tasks are
complete, or to the end of the late window. Task lengths and deadlines are the participant's own.

Model ("HB agents", naive planners, money paid after the late window): each day choose a number of pages
a (feasible: up to the pages left, at most 15), immediate cost c a² + f [a > 0]; money (valued at the
payment date): r per completed page (r = $0.20 × mean correctly found errors per completed page among
NoDeadlines participants of the same study) minus $2 per task per day completed after its deadline day;
softmax choice with precision λ over today's values. EXPc: (δ, c, f, λ); QHN: (β, δ, c, f, λ), naive
(believes future selves are exponential). Grids fixed in `configs/hb.yaml` before fitting.

1. **Primary (identification by randomized deadlines).** Both agents are fitted by EB (population
   distribution on the grid) on the NoDeadlines participants only. Each Exogenous participant is scored
   by the marginal likelihood of their daily choices under the NoDeadlines population (log Σ_θ π(θ)
   L_i(θ), with their imposed deadlines). Prediction: QHN > EXPc, paired bootstrap over Exogenous
   participants, 95 % CI excluding 0. Run first: a recovery study in this environment (synthetic
   NoDeadlines and Exogenous groups of the real sizes, generated from QHN and from EXPc populations); if
   the generating model is identified in < 80 % of synthetic replications, the primary test is reported as
   uninformative.
2. **Secondary (effects).** Observed Exogenous − NoDeadlines differences (bootstrap CI) in: pages completed
   by the end of the late window, total late days, share of pages done in the last 3 days before each
   deadline; compared with the differences predicted by simulating each fitted NoDeadlines population
   under the Exogenous schedule. Prediction: QHN's predicted effect on pages completed is closer to the
   observed effect than EXPc's.
3. **Replication** of 1 in the Supplemental Study (fit on its NoDeadlines, score its Exogenous).
4. **Descriptive replication of the OULAD submission rush:** in NoDeadlines participants, pages per day
   peak on the day each task is submitted (alignment on task submission vs on the end deadline).
5. **Descriptive:** share of Endogenous participants who set at least one deadline before the end
   (commitment demand); naive agents predict none.

Note to A14 (same day, before any analysis): the Main Study's `Session_02_PE.xlsx` contains both
sessions, so the Main Study has 124 unique participants (NoDeadlines 41, Exogenous 41, Endogenous 42),
not 195; participants are de-duplicated by participant code.

### A15 — 2026-11-09, POST HOC (written after seeing the A14 results of both studies), before running it

A14's primary test was uninformative in both studies because the recovery criterion was not met: when
the truth is exponential, the nested β-δ model wins about half of the synthetic experiments by chance
(55 % and 65 % EXP wins), which a "who wins" criterion cannot avoid for nested models. Observed point
estimates favoured QHN in both studies (+0.024 nats/day, CI including 0; +0.082, CI excluding 0).

Calibrated test (parametric bootstrap under the null): for each study, simulate 300 synthetic experiments
(NoDeadlines and Exogenous groups of the real sizes and environments) from the EXPc population fitted on
the real NoDeadlines group; refit both agents on each synthetic NoDeadlines group and compute the same
statistic as A14 (QHN − EXPc marginal log-likelihood of the Exogenous group per day). p = share of null
replications with a statistic at least as large as the observed one; pooled test: sum of the per-study
statistics against the sum of independent null draws. Reported as post hoc; significance level 0.05.
Power: the same procedure with synthetic experiments generated from the QHN-fitted population (300
replications) gives the share of replications with p < 0.05 against the null distribution.

### A16 — 2026-11-09, POST HOC grid-edge check (after seeing that most fitted β mass sits at the grid's lowest value)

The v3b β-δ populations put most of their mass at β = 0.2, the lowest grid value (e.g. 5,600 of 7,000
simulated agents in step 47). Check: refit QHN (v3b) with the β axis extended downwards
({0.05, 0.1, 0.2, 0.36, 0.52, 0.68, 0.84, 1.0}; other axes unchanged; `configs/models_v3b_lowbeta.yaml`).
Reported: where the population mass moves, the change in held-out joint log-likelihood, and whether the
QHN − EXPc difference keeps its sign. No directional prediction; quantitative statements about β in the
paper are limited to what survives this check.

### A17 — 2026-11-09, POST HOC decisive control (after the A16 diagnostic), written before running it

A16 showed that extending β downwards improves the held-out joint log-likelihood by 67 millinats/day while
leaving effort prediction unchanged (−0.7444 vs −0.7446): the gain comes from the submission decisions. In the
joint agents the submission logit is λ_s · (Q_submit − Q_continue); with the fitted h = 0 this is
λ_s · β · (δ^τ R − δ G) for β-δ agents, so β can act as a free submission-precision scale while λ_s is fixed
(3,000, the top of the v3 grid) in v3b and in the EXPc control. The present-bias signal of A11–A13.3 may
therefore be an artefact of the fixed submission precision.

Control: both agents with λ_s free on {30, 100, 300, 1,000, 3,000} and c free; h fixed at 0 (posterior mean h < 0.0002
in the v3b, EXPc and low-β fits); background as in v3b.
- EXPcs: δ (8) × c (4) × f (5) × λ (6) × ω (5) × λ_s (5) = 24,000 θ (`configs/models_v3bcs.yaml`).
- QHNcs: β {0.05, 0.1, 0.2, 0.36, 0.52, 0.68, 1.0} × δ {0.9, 0.99, 1} × c {0.001, 0.003, 0.01} × f (4) × λ (5) ×
  ω (4) × λ_s (5) = 25,200 θ (`configs/models_v3bcs_qhn.yaml`).
Decision rule (fixed now): the claim that decreasing impatience / present bias beats exponential discounting in
the joint model is kept only if QHNcs − EXPcs > 0 with a paired-bootstrap 95 % CI excluding 0 on held-out joint
log-likelihood. Otherwise the paper reports the earlier signal as an artefact of the fixed submission precision
and withdraws the claim. The same comparison on effort-only held-out log-likelihood is reported.

A17.2 (written 2026-11-09, before the A17 fits finished and before any result was seen). With h = 0 the
submission logit of the β-δ joint agent equals that of an exponential agent with the same δ, c, f and
submission precision β·λ_s: in the submission decisions β and λ_s are exactly confounded. The A13.1 recovery
(β r = 0.65–0.83) was run with λ_s fixed at its true value. Re-run it in the QHNcs fitted regime (simulate from
each module's fitted QHNcs population, refit on the QHNcs grid, 6 windows, 1,500 students × 2 replicates, joint
vs effort-only). The A13.1 conclusion ("modelling the decision to submit makes individual β recoverable") is kept
only if joint β recovery r ≥ 0.6 in ≥ 5 of 7 modules, as in A13.1; otherwise it is restated as conditional on a
known submission precision.

A17 result (2026-11-09, results/submission_precision.json): QHNcs − EXPcs = +26.1 millinats/day (95 % CI
[25.5, 26.7]) on held-out joint log-likelihood, +14.0 on effort only; positive with CI above 0 in all 7 modules.
Freeing λ_s improved EXP by +103.5 and QHN by +79.4 millinats/day. By the rule above the claim is kept, with the
A17 numbers replacing the fixed-λ_s comparisons as the primary population-level result.

A17.3–A17.5 (written 2026-11-09 after seeing the A17 result, before running any of them). The checks of A11,
A13.2 and A13.3 were all run with λ_s fixed; they are repeated with λ_s free.
- A17.3 Population-level recovery (as step 40) with the free-λ_s agents, every module, 1,000 simulated students,
  6 windows: data generated by the fitted EXPcs population must not be attributed to QHNcs in more than 10 % of
  bootstrap resamples in any module. If this fails in a module, the real-data comparison is not interpreted in that
  module; if it fails in 4 or more modules, the A17 claim is withdrawn.
- A17.4 Form: a naive hyperbolic joint agent with the same free parameters (HYPcs: k (8, incl. 0) × c (4) × f (5) ×
  λ (6) × ω (5) × λ_s (5) = 24,000 θ, h = 0; `configs/models_v3bcs_hyp.yaml`). Prediction: HYPcs − EXPcs > 0 with
  CI above 0. QHNcs − HYPcs decides the form only if its CI excludes 0; otherwise the conclusion is "decreasing
  impatience" without a specific form.
- A17.5 Cross-cohort replication: QHNcs and EXPcs refitted from scratch on the 2013 and on the 2014
  presentations. Prediction: QHNcs − EXPcs CI above 0 in both cohorts and positive in at least 10 of 13
  module-cohorts (same rule as A13.3).
- A17.6 Predictive validity (protocol of A13.4, step 44) with the QHNcs agent fitted on pre-cutoff windows; features =
  posterior means of β, log λ_s, log c, log(1 − δ), log f, log λ, ω. Predictions as in A13.4: AUC gain over M0 > 0.005,
  and a negative β coefficient (cluster-bootstrap CI below 0). The λ_s coefficient is reported without prediction.
- A17.7 Interim deadlines (protocol of A13.5, step 47) with agents drawn from the fitted QHNcs and EXPcs populations.
  Predictions as in A13.5 (which were not supported with the fixed-λ_s agents): benefit for the β-δ population in at
  least 5 of 7 modules, and a negative Spearman correlation between β and the benefit.

A17.2 result (2026-11-09, results/recovery_free_lam_s.json): supported. With λ_s free, joint β recovery r = 0.78–0.86 in
all 7 modules (fixed-λ_s A13.1: 0.65–0.83), λ_s r = 0.81–0.88. Effort-only β recovery in this fitted regime is also
high (0.63–0.82, vs 0.16–0.54 in the v3b regime): in the regime selected by the free-precision joint fit, effort alone
carries much of the information about β, and observing submission adds 0.00–0.14.

A17.3 result (2026-11-09, results/present_bias_recovery_free_lam_s.json): supported. In every module, data generated by
the fitted EXPcs population were attributed to QHNcs in 0 % of bootstrap resamples, and QHNcs-generated data in 100 %.

A17.4 result (2026-11-09, results/free_lam_s_controls.json): HYPcs − EXPcs = +13.6 [13.2, 14.0] millinats/day
(prediction supported); QHNcs − HYPcs = +12.5 [12.0, 13.0] (all 7 modules; effort only +2.5 [2.2, 2.7]); by the rule the
form is β-δ. Caveat noticed after the result: QHNcs has one more parameter than HYPcs and EXPcs (δ; 6–38 % of the
fitted mass at δ < 1 depending on the module).

A17.8 (written 2026-11-09 after the A17.4 result, before fitting). Equal-parameter test: the β-δ joint agent with δ = 1
(the specification of CLAUDE.md §6.1), c and λ_s free: β {0.05, 0.1, 0.2, 0.36, 0.52, 0.68, 1} × c (3) × f (4) × λ (5) ×
ω (4) × λ_s (5) = 8,400 θ (`configs/models_v3bcs_qhn1.yaml`); six free parameters like HYPcs and EXPcs.
Predictions: (a) QHN1cs − EXPcs > 0 with CI above 0; (b) the form is attributed to β-δ only if QHN1cs − HYPcs has its
CI above 0, to the hyperbolic only if below 0, and is otherwise undetermined; A17.4's verdict on the form is replaced by
this one.

A17.5 result (2026-11-10, results/free_lam_s_controls.json): supported. Refitted from scratch on each cohort, QHNcs −
EXPcs = +26.9 [26.0, 27.7] millinats/day (2013) and +25.9 [25.1, 26.6] (2014); positive with CI above 0 in 13 of 13
module-cohorts.

### A18 — 2026-11-10, POST HOC audit control (grid range and resolution), written before running

Audit finding (full review of the joint-model code, session 6). For today's effort choice the β-δ agent is an
exponential agent with rescaled parameters, λ(−C(e) + β M) = λβ(−C(e)/β + M): choice precision λβ, costs c/β and f/β,
while the plan keeps c and f. On the A17 grids the β-δ agent therefore reaches today-values the exponential grid
does not contain: c/β up to 0.2 (EXPcs: c ≤ 0.03), f/β up to 4 (EXPcs: f ≤ 1), λβ down to 0.15 (EXPcs: λ ≥ 3), and
21 cost levels instead of 4. Part of the A17 advantage (+26.1 millinats/day) could be grid range or resolution rather
than present bias. The on-grid false-alarm check (A17.3) cannot see this.

- A18.1 Off-grid false alarms. In every module, 1,000 students simulated from the fitted EXPcs population with every
  continuous parameter jittered off the grid (log-uniform within ± half a grid step: c, f > 0, λ, λ_s, 1 − δ; ω ± 0.125
  clipped to [0, 0.95]), 6 windows; EXPcs and QHNcs fitted on odd windows, compared on even windows as on real data.
  Reported: QHNcs − EXPcs per day and the share of bootstrap resamples won by QHNcs.
- A18.2 Wide exponential agent (EXPw), a superset of the EXPcs grid: δ (8, as EXPcs) × c {0.001, 0.002, 0.003, 0.006,
  0.01, 0.03, 0.1, 0.2} × f {0, 0.01, 0.05, 0.2, 1, 4} × λ {0.2, 0.75} ∪ EXPcs's 6 values × ω (5) × λ_s (5) = 76,800 θ
  (`configs/models_v3bcsw.yaml`), h = 0; likelihoods streamed in float32 (the table does not fit in memory).
- Decision rule (fixed now): the population-level claim "present bias beats exponential discounting in the joint
  model" is kept only if QHNcs − EXPw > 0 with a paired-bootstrap 95 % CI excluding 0 on held-out joint
  log-likelihood AND, in A18.1, the off-grid false advantage is below half of the real advantage in at least 5 of 7
  modules. Otherwise the claim is withdrawn and the paper reports the A17 advantage as a grid artefact. Whatever the
  outcome, QHNcs − EXPw replaces QHNcs − EXPcs as the primary number.
- A18.3 The same range problem exists in the external test (A14–A15): the HB β-δ grid reaches c/β up to 1.5, f/β up
  to 50 and λβ down to 0.02, the HB exponential grid stops at c = 0.3, f = 10, λ = 0.1. Both studies are re-run with a
  wide exponential grid, a superset of the original: δ (6) × c {0.003, 0.01, 0.03, 0.1, 0.3, 1, 1.5} × f {0, 0.3, 1, 3,
  10, 30, 50} × λ {0.02, 0.05} ∪ the original 6 = 2,352 θ (`configs/hb_wide.yaml`; β-δ grid unchanged, 2,700 θ), with
  the same primary statistic, effect predictions and calibrated bootstrap (A15). No directional prediction; the
  wide-grid numbers replace the original ones as the primary external result, whatever they are.

A17.6 result (2026-11-10, results/exp3_free_lam_s.json): both predictions supported. AUC 0.736 → 0.771 (mean fold gain
+0.035); standardised β coefficient −0.20 [−0.26, −0.14]. λ_s coefficient +0.69 [0.63, 0.74] (no prediction). No gain
for the black box (0.819 → 0.819).
A17.7 result (results/exp4_free_lam_s.json; simulation): neither prediction supported. Three deadlines lower the mean
reward of the β-δ populations in 7 of 7 modules (−1.0 % to −9.9 % of the maximum) and of the exponential populations
in 7 of 7; Spearman ρ(β, benefit) = +0.08.

A17.8 result (2026-11-10, results/free_lam_s_controls.json): with δ = 1 (six parameters, as EXPcs and HYPcs) the β-δ
agent beats EXPcs by +25.8 [25.3, 26.4] millinats/day and HYPcs by +12.2 [11.8, 12.7] (CI above 0 in all 7 modules;
effort only +1.5 [1.2, 1.8]). By the rule the form is β-δ: the advantage over the hyperbolic agent is not due to the
extra parameter. It is located almost entirely in the submission decisions.
A18.1 result (results/offgrid_false_alarm.json): supported. With an exponential truth off the grid, QHNcs − EXPcs is
between −2.6 and +2.8 millinats/day across modules (real data: +12.9 to +34.8), below half of the real advantage in 7
of 7 modules. In one module (DDD) the small false advantage (+2.8, 8 % of the real one) is positive in all bootstrap
resamples: grid effects exist but are an order of magnitude smaller than the observed advantage.
A18.2 result (results/submission_precision.json, block A18_2; fit results/fits_v3bcsw.parquet): supported. On the same
26,637 students, QHNcs − EXPw = +24.4 [23.8, 24.9] millinats/day on held-out joint log-likelihood (effort only +12.6
[12.2, 13.0]); CI above 0 in 7 of 7 modules (+13.2 in GGG to +33.5 in DDD); 67 % of students better predicted by QHNcs.
The wider grid improves the exponential agent by only +1.7 [1.6, 1.9] over EXPcs. Decision rule: both conditions met
(A18.1 below half in 7 of 7 modules) → the claim is kept, and +24.4 replaces +26.1 as the primary number.
A18.3 result (results/hb_main_wide.json, hb_supp_wide.json, hb_bootstrap_wide.json): mixed; these numbers replace the
A14–A15 ones as the primary external result. Main Study: QHN − EXP = +86.0 [39.2, 135.5] millinats/day, recovery
criterion met (exponential truth identified in 100 %, β-δ truth in 95 % of 20 synthetic experiments), calibrated
p = 0.003 (1/301, the minimum with 300 replications; power 100 %). Supplemental Study: +2.0 [−12.7, 16.9], recovery not
met (β-δ truth identified in 65 %), p = 0.130 (power 17 %). Pooled p = 0.003, carried by the Main Study. With the
original grid the pattern was the reverse (Main +23.5, p = 0.093; Supplemental +82.3, p = 0.053): the wide grid makes
the exponential population predict the Exogenous group worse in the Main Study (−62.4) and better in the Supplemental
Study (+80.3). The predicted effects of imposed deadlines remain closer to the observed ones for β-δ on both outcomes
in both studies. Reading: consistent with present bias, not robust to the grid of the comparison model at n ≈ 40 per
group.

### A19 — 2026-11-14, independent descriptive replication of the rush to submission (written before any analysis of timing)
Data: ISILA piloting curated xAPI dataset (López-Pernas et al., Zenodo, DOI 10.5281/zenodo.18793674, CC BY 4.0;
`isila_all.csv`, md5 f1e7196930dd2fac3493d6ce286a7964): 183,945 timestamped events of 761 learners in 11 courses at 5
universities (Canvas, Moodle, LAMS), 2025. What has been looked at before writing this: the column names, the counts of
verbs, object types, courses and universities. Nothing about timing. The dataset has no assessment deadlines, so no agent
is fitted; this tests only the descriptive claim that study activity is organised around the day work is handed in.
- Unit: a (learner, course, calendar day UTC) with at least one event whose verb is "submitted" (a submission day).
- Activity on a day: number of that learner's events in that course on that day, excluding events with verb
  "submitted", "attained grade for" or "received" and excluding every event on an object that the learner submitted
  that day (so the peak is not the act of submitting itself).
- Statistic: mean activity on days −5 … +3 relative to the submission day (0 where the learner has no event).
- A19.1 Prediction: mean activity is higher on day 0 than on day −1 and than on day +1 (95 % CIs of both differences
  above 0; bootstrap over learners, 2,000 resamples).
- A19.2 Prediction: the same sign of both differences in at least 4 of the universities that have at least 30
  submission days (and in all of them if fewer than 4 qualify).
- Robustness (reported, no prediction): isolated submission days only (no other submission day of the same learner and
  course within ±3 days); "viewed" events only.
- If A19.1 fails the paper says so. Whatever the outcome, this is a description: it says nothing about present bias.

### A20 — 2026-11-14, sophisticated β-δ joint agent (written before any fit; the agent is implemented and unit-tested)
The joint agents so far are naive and plan with a max over future choices. Most participants of the randomized
experiment who could choose set themselves interim deadlines, a sign of partial sophistication. A20 asks whether a
sophisticated agent describes the OULAD students better than a naive one. To isolate awareness of present bias from
awareness of one's own choice noise, three agents with the same choice rule and grids are fitted (EB on odd windows,
held-out even windows, as before; background, c and λ_s free, h = 0):
  QHNsoft — naive: its plan is the expectation under its own noisy future choices WITHOUT present bias
            (`configs/models_v3bcs_qhnsoft.yaml`, 25,200 θ);
  QHS     — sophisticated: the expectation under the choices its present-biased future selves will actually make
            (`configs/models_v3bcs_qhs.yaml`, same grid; equal to QHNsoft when β = 1, unit-tested);
  EXPsoft — exponential with the same noise-aware plan (`configs/models_v3bcs_expsoft.yaml`, 24,000 θ).
- A20.1 Discriminability (checked before the comparison is interpreted): in every module, 1,000 students × 6 windows
  simulated from the fitted QHNsoft population and from the fitted QHS population; both agents refitted. A module is
  informative if the generating agent wins (held-out joint log-likelihood) in at least 90 % of 1,000 bootstrap
  resamples for both truths.
- A20.2 Naive or sophisticated? QHS − QHNsoft, held-out joint log-likelihood per day, paired bootstrap over students,
  pooled and per module. No directional prediction. Rule: "sophisticated" if the pooled CI is above 0, "naive" if below,
  "undetermined" otherwise; the pooled label is interpreted only if at least 5 of 7 modules are informative in A20.1,
  and per-module labels only in informative modules.
- A20.3 Present bias among noise-aware agents (secondary; the primary comparison stays A18.2). Prediction: the better
  of QHNsoft and QHS beats EXPsoft (pooled CI above 0, positive in at least 5 of 7 modules). Reported next to it:
  QHNsoft − QHNcs (does noise-aware planning itself fit better than max planning?). If the prediction fails, the paper
  says that the present-bias advantage depends on the planning assumption.
- Limits stated in advance: EXPsoft uses the EXPcs grid, not the wide grid of A18.2 (which changed the comparison by
  +1.7 millinats/day); full sophistication is the polar case, partial sophistication is not modelled.

A19 result (2026-11-14, results/isila_replication.json): both predictions supported. 2,350 submission days of 367
learners (of 761; 3 of the 5 universities record submissions). Mean other activity: 16.2 events on the submission day,
2.6 the day before, 2.5 the day after (differences +13.6 [12.1, 15.2] and +13.8 [12.2, 15.3]); same sign in 3 of 3
universities (BMU +1.5/+1.7, UEF +17.6/+20.5, ULe +27.0/+25.6). Isolated submission days: 19.7 vs 1.9 and 2.4. Page
views only: 5.3 vs 1.5 and 1.6 (+3.8 [3.3, 4.4], +3.7 [3.1, 4.3]) — the conservative figure, since part of the peak is
work done in one sitting (quiz answers). Descriptive only.

A20 result (2026-11-15, results/sophistication.json; fits results/fits_v3bcsqs.parquet, fits_v3bcsqn.parquet,
fits_v3bcse.parquet; 26,637 students).
- A20.1: informative in 7 of 7 modules (the generating agent wins in 100 % of resamples for both truths, every module).
- A20.2: label "naive", pooled and in each of the 7 modules. QHS − QHNsoft = −14.7 [−15.1, −14.4] millinats/day on
  held-out joint log-likelihood (effort only −2.3); modules −8.1 (EEE) to −21.9 (GGG); QHNsoft predicts better for 66 %
  of students.
- A20.3: supported. QHNsoft − EXPsoft = +35.6 [35.0, 36.2] (effort only +17.1), positive in 7 of 7 modules; QHS −
  EXPsoft = +20.9 [20.3, 21.4]. Noise-aware planning itself fits slightly worse than max planning: QHNsoft − QHNcs =
  −6.3 [−6.7, −5.9] (better in CCC only), so the max-planning agents stay the primary ones and A18.2 the primary number.
- Population mean β: 0.17 (QHNsoft), 0.33 (QHS).
