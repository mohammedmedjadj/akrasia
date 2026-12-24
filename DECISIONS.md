# DECISIONS.md

Every default chosen without asking Mohammed (CLAUDE.md §1.10), with the reason. Newest at the bottom.
Format: `D-NNN (date) — decision. Reason.`

## Setup

- **D-001 (2026-11-01) — Python packaging with `uv` + `pyproject.toml` + `uv.lock`.** Fast,
  reproducible lockfile. Heavy optional deps (`jax`, `streamlit`, `numpyro`) are optional extras
  (`uv sync --extra jax --extra app`) so the core data pipeline installs in seconds.
- **D-002 (2026-11-01) — Script numbering:** `01_download`, `02_download_zm`, `03_trajectories`,
  `04_exp1`, `05_zm_sample`; later steps continue at `06_…`. Each script only calls `src/akrasia/`.
- **D-003 (2026-11-01) — New verified references are kept in `docs/literature_check.md`** and copied
  into CLAUDE.md §12 at the moment the paper first cites them. CLAUDE.md was committed verbatim as
  requested, so it is not edited on Day 1.

## Data (OULAD, §5)

- **D-004 (2026-11-01) — Unit of analysis = student-presentation** (a student registered in one
  module presentation). The "32,593 students" of the spec are 32,593 registrations
  (`studentInfo` rows) of 28,785 unique `id_student`s; both counts are in `results/data_counts.json`.
- **D-005 (2026-11-01) — Assessments sharing a deadline form one window.** In several presentations
  2–7 assessments share the same deadline (BBB TMA+CMA pairs; FFF/GGG end-of-module CMAs). Applying
  §5.1 literally would give the 2nd one a 0-day window. We keep one window per distinct deadline;
  its representative assessment (used for submission/score) is the highest-weight one, ties → TMA
  before CMA → lowest id. `n_same_deadline` is stored.
- **D-006 (2026-11-01) — "Registered for the whole window"** = `date_registration ≤ window start`
  (non-missing) AND (`date_unregistration` missing or > deadline). Removes 274 pairs beyond the
  unregistration filter.
- **D-007 (2026-11-01) — Banked assessments dropped** (`is_banked = 1`: result carried over from a
  previous presentation, so in-window effort is not about this assessment). Removes 1,458 pairs.
- **D-008 (2026-11-01) — Study activity types** = `oucontent, resource, subpage, quiz, url, forumng`
  exactly as in §5.2. All other types (homepage, page, oucollaborate, questionnaire, ouwiki,
  dataplus, externalquiz, glossary, ouelluminate, dualpane, repeatactivity, htmlactivity,
  sharedsubpage, folder) are excluded. Recorded in `configs/data.yaml`.
- **D-009 (2026-11-01) — Tertile cut-offs** computed per module on all *in-window* non-zero
  student-days. Level 1 if clicks ≤ q1, 2 if ≤ q2, else 3 (integer ties make the three levels only
  approximately equal: shares in `results/trajectory_counts.json`). Cut-offs in
  `results/effort_cutoffs.json`.
- **D-010 (2026-11-01) — Pairs with zero study clicks in the whole window are kept** (15 % of
  pairs). Doing nothing is a valid behaviour for the agents; dropping them would bias towards
  workers. Count reported.
- **D-011 (2026-11-01) — Activity before day 0 is ignored** (first window starts at day 0 as in
  §5.1).
- **D-012 (2026-11-01) — Processed parquet committed?** `data/processed/trajectories.parquet` is
  ~5 MB (< 50 MB, §1.4), so it is committed, with the CC BY 4.0 attribution in README.

## Experiment 1

- **D-013 (2026-11-01) — Trajectory clustering.** Curves = cumulative effort / total effort sampled
  at 20 relative-time points (windows have different lengths H, so time is normalised to [0, 1]).
  Pairs with zero total effort (22,353) cannot be normalised and are excluded from clustering
  (reported). Silhouette on a 20,000-pair sample picked **k = 2** (0.39; k = 3: 0.33). Names given
  after inspecting the centroids: **"steady"** (64 %, close to the uniform diagonal, slightly
  front-loaded) and **"late rush"** (36 %, ~48 % of the window's effort in its last 15 %).
- **D-014 (2026-11-01) — 95 % CI in Figure 1** (v1: mean ± 1.96 SE over pairs; replaced 2026-11-01 by a
  student-cluster bootstrap, 1,000 Poisson-weight resamples of students). Original note: pairs
  of the same student are not independent, so these CIs are slightly too narrow; acceptable for a
  descriptive figure, to be replaced by a student-cluster bootstrap in the paper version.

## Zhang & Ma (2024) data

- **D-015 (2026-11-01) — n = 84 sample** = rows of `FollowUpStudymatrixDf_finalpaper_loose7Credit.csv`
  with non-missing `DiscountRate_lnk`, exactly as the authors' notebook (cell 59). We checked that
  the missing ln k rows are exactly the 9 students flagged by the two pre-registered exclusion
  criteria (3 attention-check failures, 7 always-same-option, 1 overlap); no random responders
  (`SubjectExclusion.m`). MUCD computed as in their cell 29. Reproduction is exact: n = 84,
  Pearson r(ln k, MUCD) = 0.2823 (paper 0.28), mean MUCD 49.595.
- **D-016 (2026-11-01) — Trajectory length is 110 daily entries** (days 0–109) in the OSF data, not
  109: we keep all 110 (H = 110 in the validation environment unless Day 4 shows a reason not to).
- **D-017 (2026-11-01) — Raw Zhang & Ma files and the per-student parsed table stay in
  `data/raw/zhang_ma/` (gitignored)**; only aggregate numbers go to `results/zm_sample.json`.

## Agents, tables, recovery (Day 2)

- **D-018 (2026-11-01) — Parameter grids** (`configs/models.yaml`): δ ∈ {1 − geomspace(0.5, 0.001, 24)} ∪ {1}
  (EXP); k ∈ geomspace(0.001, 10, 25) (HYP); β ∈ linspace(0.2, 1, 25) (QHN, QHS);
  c ∈ geomspace(1e-4, 0.3, 20); λ ∈ geomspace(1, 3000, 12). Ranges chosen so that the marginal
  reward of one effort level (≈ 1/κ ≈ 0.05–0.17) spans "work is free" to "never worth working",
  and λ spans "random" to "nearly deterministic". 6,000 θ per model as in §6.4.
- **D-019 (2026-11-01) — Policy tables are indexed by τ (days left) only**, not by window length:
  all four agents look only forward from today, so one table τ = 0…34 serves every window
  (H ≤ 35). Tables are 356 MB per model × module in float32 and are recomputed on the fly (≈ 5 s)
  instead of being stored. No local L-BFGS refinement in v1 (grid MLE only).
- **D-020 (2026-11-01) — Recovery result and "identifiable region".** Over the full grid, c and λ
  are recovered (r = 0.75–0.88, log scale) but the discount parameter is NOT (r = 0.27–0.41): when
  choices are nearly random (small λ) or effort is nearly free / never worth it (extreme c), the
  discount leaves no trace in behaviour. Inside the region fitted λ ≥ 100 and
  0.001 ≤ fitted c ≤ 0.03 (chosen from the simulation study only, before fitting real data;
  ≈ 17–20 % of the sampled prior) the discount is recovered: HYP r = 0.92, QHN 0.79, QHS 0.78,
  EXP 0.67 (just below the 0.7 target → EXP δ is treated as not recoverable). Decision:
  discount parameters are interpreted only for units inside this region; the share of real
  units inside is reported. See prereg amendment A1.
- **D-021 (2026-11-01) — Model recovery is weak**: 29 % correct overall (chance 25 %), 43 % for
  agents inside the identifiable region (diagonal is the plurality in every row). Per-student
  "best model" labels are therefore noisy; population-level held-out log-likelihood is reported
  next to the per-student shares, and the confusion matrix is reported as is.
- **D-022 (2026-11-01) — Model change: a fixed cost of getting started, f·[e > 0].** A diagnostic
  fit of the original 3-parameter agents (δ/k/β, c, λ; cost c·e²) on ONE module (AAA, 717 units)
  showed that all four agents predicted held-out days *worse* than a trivial per-student
  multinomial baseline with the same number of parameters (median held-out log-lik per day −1.13
  vs −0.94; agents better for only ~10 % of students), with fits piling up at grid edges. Cause:
  real students either do nothing (74 % of days) or work at any level 1–3 about equally often; a
  pure convex cost c·e² cannot produce this "hurdle" pattern (log-odds of e = 1, 2, 3 vs 0 would
  have to be equal and negative, impossible with −λc·e² + b·e). Adding f·[e > 0] (the effort of
  starting a study session, a central idea in procrastination research) fixed most of the gap
  (median −0.96 vs baseline −0.94; agents better for ~42 %). f is added to all four models.
  The multinomial baseline is kept as a reference model in Experiment 2.
- **D-023 (2026-11-01) — c fixed at 0.003, free parameters = (discount, f, λ).** With four free
  parameters the discount was not recoverable anywhere (r ≤ 0.6, c and f trade off). Fixing c at
  0.003 (the median fitted c of all four models in the AAA diagnostic) restores three free
  parameters per model as in §6.1 and makes the discount recoverable for units with fitted
  λ ≥ 100 (≈ 50 % of simulated agents): r = 0.71 (EXP log(1−δ)), 0.92 (HYP log k), 0.75 (QHN β),
  0.75 (QHS β); f r = 0.65–0.69, λ r ≈ 0.91. Model recovery: 33 % correct overall, 39 % inside
  the region (chance 25 %); EXP and HYP are often confused with each other. Grid v3: 25 discount
  × 16 f (incl. 0) × 16 λ = 6,400 θ. A sensitivity analysis with c ∈ {0.001, 0.01} is to be run
  (PROGRESS.md).
- **D-024 (2026-11-01) — Grid v4: ranges widened after boundary pile-ups.** With grid v3, about
  half of the real fits sat on a grid edge (f = 0.3 max, β = 0.1 min, EXP δ = 0.5 min). Ranges
  widened to δ ∈ [0.1, 1], k ∈ [0.001, 100], β ∈ [0.04, 1], f ∈ {0} ∪ [0.001, 3]. Recovery rerun on
  v4 (rule 6): over the uniform simulation prior, recovery of the discount drops because many
  simulated agents (large f) almost never work. New identifiable region (fitted λ ≥ 100 and
  0.003 ≤ fitted f ≤ 0.3; selected among 60 threshold combinations on simulated data only):
  r = 0.75 (EXP), 0.85 (HYP), 0.77 (QHN), 0.77 (QHS), ≈ 30 % of simulated agents. Model recovery
  29 % overall, 32 % inside (EXP over-selected as winner: when the truth is HYP, EXP wins more often
  than HYP). Prereg amendment A3.

## Experiments 3–4, hierarchical model

- **D-025 (2026-11-01) — Experiment 3 settings** (`configs/predict.yaml`): cutoff day 100, windows
  with deadline < 100, students registered at day 100; parameters = the population-best model of
  Experiment 2 fitted (grid MLE) on those windows only; raw features = weekly effort sums (weeks
  0–14), total effort/clicks, active days and share, mean last-3-days share, mean submission
  lateness, share not submitted. Assessment *scores* are deliberately excluded (not in §7).
  5-fold GroupKFold by module-presentation (22 groups). LightGBM default-ish settings, no tuning.
- **D-026 (2026-11-01) — Experiment 4 simulation design** (`configs/simulate.yaml`): H = 35; a
  schedule = consecutive segments, effort counts toward the current segment only; segment j gets
  reward weight L_j/H and reward (L_j/H)(1 − exp(−E_j/(κ L_j/H))), so the total task and maximum
  reward equal the single-deadline case. Completion = total reward ≥ 0.8. Agents = each unit's
  full-data parameters of its best model (by full-data log-likelihood), plus "QHN for all" and
  "QHS for all" sets. 200 runs per agent. S3 (self-chosen) only for QHS: the agent picks among
  S0/S1/S2 the schedule with the highest long-run value W. Optimal schedules: one representative
  agent per (best model × discount quintile) = median parameters of the cell, κ = median κ, all
  schedules with 0–3 interim deadlines at days {5, 10, …, 30}, 2,000 runs each.
- **D-027 (2026-11-01) — Hierarchical model = empirical Bayes on the grid** (non-parametric
  population distribution per module × model, estimated by EM), not NumPyro. Reason: it reuses the
  exact likelihood tables, runs in minutes on CPU and gives the demo its population prior. A
  parametric NumPyro version stays in the backlog.
- **D-028 (2026-11-01) — Experiment 5 settings.** One learned curve D(s) per module, fitted on 400
  randomly chosen units with ≥ 2 windows per module (CPU budget; JAX memory), per-unit f and λ
  initialised at the QHN fit-window MLE; c fixed (0.003). Soft-max temperature annealed
  0.03 → 0.01 → 0.003, L-BFGS-B (scipy, JAX gradients), 60 iterations per temperature. Held-out
  evaluation at temperature 0.003 on the even windows of the same units, compared with the
  parametric agents' held-out log-likelihood on the same units and windows (grid MLE).
  Correctness check: `tests/test_neural_discount.py` shows the learned planner reproduces QHN
  when D is a β step.
- **D-029 (2026-11-01) — LaTeX is not compiled in the cloud VM** (no TeX installation; downloading
  an external TeX binary was blocked by the environment's permission policy). `paper/main.tex`
  + `paper/numbers.tex` + `paper/refs.bib` + `figures/*.pdf` compile on Overleaf.
- **D-030 (2026-11-01) — Self-experiment privacy default.** `data/self/worklog.csv` and
  `data/self/private/` are gitignored; only `worklog_template.csv` is committed. Mohammed decides
  whether to publish anything.
- **D-031 (2026-11-01) — README and paper numbers are generated** by `scripts/15_readme.py` and
  `scripts/14_paper_numbers.py` from `results/` (rule §1.1).
- **D-032 (2026-11-01) — Hierarchical EM vectorised** (likelihoods exponentiated once per unit,
  then matrix–vector products); identical results to the logsumexp version on module AAA, ~10×
  faster. The posterior predictive check uses only grid points in the population support
  (π > 1e-8·max π).
- **D-033 (2026-11-01) — Experiment 4 observational check uses the rush ratio** (last-3-days share
  divided by the uniform share 3/H). The raw share correlates −0.91 with window length purely
  mechanically (3 days are a smaller fraction of a longer window); the normalised ratio does not
  (ρ = 0.15, p = 0.51). Both are stored in `results/exp4_summary.json`.
- **D-034 (2026-11-01) — Deterministic simulation order.** Polars `group_by` does not guarantee
  group order, which made seeded simulations differ between runs; Experiment 4 now sorts and uses
  `maintain_order=True`. Experiment 5 uses one seed per module (resumable runs).

## Mohammed's decisions

- **D-035 (2026-11-01, Mohammed)** — Pitch and paper use the number of student-presentations
  actually calibrated (27,769, generated from `results/`), not the 32,593 OULAD registrations.
- **D-036 (2026-11-01, Mohammed)** — Author: Mohammed Reda Medjadj (family name Medjadj).
- **D-037 (2026-11-01, Mohammed)** — The first-version results will NOT be published. The model must
  be substantially improved first; the paper stays a working draft until then.

## Model v2 (prereg A4–A5)

- **D-038 (2026-11-01) — Weekday bias.** 124/125 windows end on the same weekday within their
  presentation, so the weekday is τ mod 7. A module-level logit bias for working, b(τ mod 7), is
  estimated from fitting windows on days τ ≥ 7 (`src/akrasia/weekday.py`) and added to every
  agent's choice logits. Naive planners do not anticipate it; QHS anticipates it through its model
  of future selves. Amplitude ≈ ±0.3 logits (two or three low days per week).
- **D-039 (2026-11-01) — Free δ in the β-δ agents.** D(0) = 1, D(s ≥ 1) = β δ^s with δ on an
  8-value grid in [0.5, 1]; QHN(β = 1, δ) equals EXP(δ) exactly (test). Grids: EXP/HYP 3,600 θ,
  QHN/QHS 18,432 θ (`configs/models.yaml`).
- **D-040 (2026-11-01) — Empirical Bayes is the primary estimator** (v2), computed in the same
  pass as the grid MLE (`compare.fit_module`).
- **D-041 (2026-11-01) — Inference moved to the population level** after the v2 recovery study
  (prereg A5): per-student discount parameters and per-student model labels are not recoverable
  from 6 windows of ≤ 35 days with 4 effort levels; population-level model comparison is.
- **D-042 (2026-11-01) — NumPyro hierarchical model.** Parametric population (multivariate normal
  on transformed axes, discretised on the grid, LKJ(2) correlations) marginalised over the cached
  grid log-likelihoods (`src/akrasia/bayes_hier.py`). NUTS on all students × full grid was too slow
  on the VM (> 15 min for 200 iterations on 300 students of one module while other jobs ran), so
  it is run on student subsamples and likelihood-restricted grids, as a robustness check of the
  non-parametric EB results, not as the primary estimator.
- **D-043 (2026-11-01) — Fifth competitor URG** (prereg A6): undiscounted planner with
  urgency-gated choice precision λ·(1 + u/(1+τ)). Recovery: u not recoverable per student
  (EB r = 0.39); population-level URG vs EXP perfectly distinguishable (100 % of bootstrap
  resamples in both directions), so the population comparison is informative.
- **D-044 (2026-11-01) — Post-fit population recovery** (`results/population_recovery.json`):
  simulating 2,000 students from the fitted DDD/BBB population distributions and refitting shows
  (i) f and λ population medians recovered exactly; (ii) the share of students with β < 1 is
  over-estimated (DDD 0.36 → 0.60; BBB 0.50 → 0.64), so real-data shares are upper bounds;
  (iii) with realistic parameters a QHN-generated population is attributed to QHN in DDD but to
  EXP in BBB, so the population-level QHN-vs-EXP comparison (H5) has insufficient power/validity:
  "QHN not better than EXP" does not show that present bias is absent.
- **D-045 (2026-11-01) — Experiment 4 v2** samples 1,500 agents per module × model from the fitted
  EB population distributions (prereg A5 point 4), with δ and the weekday bias (aligned to calendar
  days for interim deadlines, `simulate.segment_bias`). Optimal schedules use median parameters per
  (model × discount quintile) without weekday bias.
- **D-046 (2026-11-01) — Grid adequacy** (`results/grid_refinement.json`): continuous L-BFGS refinement
  of 150 DDD students gains a median 0.003 (EXP) / 0.0002 (QHN) nats/day; refinement starts are
  clipped away from grid boundaries (f = 0 → 1e-4, δ = 1 → 0.9999), which explains small negative
  gains. Reported as a caveat for between-agent differences of a few millinats/day.
- **D-047 (2026-11-01) — v1 artefacts archived** in `results/v1/` (summaries, v1 config, v1
  hierarchical script and outputs); the paper's Appendix A reads v1 numbers from there.
- **D-048 (2026-11-01) — NumPyro scope.** Run for EXP on GGG and AAA (200 students, 200 warm-up +
  200 draws, one chain); the QHN fit (4-D population, 18k grid points) did not finish within the
  session's compute budget and was stopped. Reported as indicative robustness only.
- **D-049 (2026-11-01) — Reproducibility check.** A fresh clone reproduces the Day-1 outputs byte for
  byte; JSON outputs built from Polars group-bys are written with sorted keys.

## Session 3 (2026-11-02)

- **D-050 (2026-11-02, delegated by Mohammed) — Paper title**: "What Daily Study Logs Can and Cannot
  Reveal About Procrastination: Discounting Agents Calibrated on 27,769 Course Enrolments". Reason:
  the main contribution of v2 is the identifiability analysis; the number is generated (`\nUnits`).
- **D-051 (2026-11-02) — Data-design study** (`scripts/23_data_design.py`, simulation only): 800
  students per design drawn from the fitted DDD QHN/EXP populations, 3–48 windows each, one simulated
  population per design. Individual β never reaches r = 0.7 (max 0.58 at 48 windows); δ reaches 0.95 at
  48; population-level detection of present bias becomes reliable from ≈ 24 windows (power 0.81, false
  alarms 0.00), not at the OULAD median of 6 (power 0.04). Grid-resolution differences between EXP and
  QHN may produce some false alarms.
- **D-052 (2026-11-02) — Submission-aware robustness (A7) result**: 5,510 pairs submitted before their
  window were dropped and 50,594 truncated; all v2 conclusions hold (URG −33 millinats/day vs EXP; HYP
  worse than EXP; QHN ≈ EXP); the deadline-day dip shrinks (τ1 − τ0 gap 0.152 → 0.127) but remains.
- **D-053 (2026-11-02) — `make all` runs sequentially.** The fit step peaks at ≈ 8 GB on the largest
  module (BBB, QHN/QHS, 18,432 θ × 6,526 students, float64 log-likelihood matrices + EM). Running four
  heavy targets in parallel was killed by the OOM killer (16 GB VM); sequentially every step stays
  under the ~10 GB budget of rule 9. At most one light target (Exp 5, data design) may run alongside.
- **D-054 (2026-11-03) — Two ordering bugs found by the clean-clone `make all`** and fixed: (i) the
  weekly feature columns of Experiment 3 came from a Polars pivot whose order varies between runs,
  which changed the LightGBM AUC in the 4th decimal (0.8196 vs 0.8192) — columns are now sorted;
  (ii) the PPC summary iterated models in pivot order — now sorted. Experiment 3 and the PPC were
  re-run; reported numbers (3 decimals) are unchanged.
- **D-055 (2026-11-03) — Data-design seeding fixed** (found by the clean-clone run): replicate 0 used a
  single random stream across designs, so a resumed run gave different numbers. Each (replicate, design)
  now has its own stream (`default_rng([seed, rep, n_windows])`); a test run confirms resume-invariance.
  Re-run results (mean of 3 replicates): individual β r = 0.27 / 0.42 / 0.37 / 0.56 / 0.62 for
  3 / 6 / 12 / 24 / 48 windows (never ≥ 0.7); detection of a present-biased population 0.23 / 0.27 /
  0.55 / 0.91 / 1.00; false alarms 0.64 / 0.19 / 0.25 / 0.01 / 0.00 — so population-level comparisons
  are unreliable below ≈ 24 windows per student.
- **D-056 (2026-11-03) — NumPyro check: in `make all`, seeded per fit, 3 subsamples.** The clean-clone run
  showed that `results/numpyro_hier.json` was not produced by `make all` (paper macros undefined, test
  failed) and that the 200-student subsample of a fit depended on which fits had run before (one random
  stream for the whole loop, resumed runs). Now: `make numpyro` is part of `make all` (EXP on GGG and AAA,
  ≈ 10 min); each (module, model, subsample) has its own seed; each fit is repeated on 3 independent
  subsamples. Result: the posterior mean of the population median δ moves across subsamples (GGG
  0.38–0.57, AAA 0.78–0.86), about as much as a single fit's 95 % interval, so the paper reports the range
  and treats NumPyro as indicative only. Earlier single-subsample values (GGG 0.47, AAA 0.85) are superseded.
- **D-057 (2026-11-09) — Session-4 analyses (prereg A8), defaults chosen without asking.**
  (1) Exp 4 mechanism: QHN with δ = 1, no weekday bias, κ of DDD, β × λ grid 10 × 13, f ∈ {0, population
  median}, 400 runs per cell. (2) Identification: Fisher information computed exactly by propagating the
  effort-state distribution under the agent's policy (finite-difference scores, ε = 10⁻³), validated
  against a Monte-Carlo estimate in a test; 24 QHN parameter points. (3) Deadline-day term: module-level
  logit d on τ = 0 chosen on the grid {−3, −2, −1.5, −1, −0.6, −0.3, 0, 0.3, 0.6} by the EB marginal
  likelihood of the fit windows under EXP, then held fixed for all agents. (4) Reliability: students with
  ≥ 4 windows, posterior means from odd vs even windows with the full-data population prior; model-implied
  benchmark re-simulates the same students (same window lengths) from the fitted population. (5) Ceiling:
  LightGBM (300 rounds, 63 leaves, learning rate 0.1) on test windows with 5-fold GroupKFold by student;
  person features from fit windows only; window length H is an extra feature the agents do not use.
  (6) Submission alignment uses TMAs only (a CMA is submitted through a quiz whose clicks count as effort).
- **D-058 (2026-11-09) — Model v3 candidate (agents that choose when to submit), design only.**
  The grade is valued at the deadline whatever the submission day and an open task costs h per day; a
  first version that paid the grade at submission made every impatient agent submit an empty assignment
  on day one and was rejected. Two-stage choice (effort softmax λ, then logistic submission with its own
  precision λ_s): a single softmax over the 8 joint actions makes submission a coin flip every day at the
  fitted precision. Not fitted to real data; recovery and pre-registration (A9) come first
  (`docs/model_v3_submission.md`).
- **D-059 (2026-11-09) — First fit of the v3 candidate (A9).** Grids in `configs/models_v3.yaml`
  (EXP 12,480 θ, QHN 6,912 θ; coarser than v2 because of h and λ_s; tables 1.5 GB per module for EXP);
  naive "max" planning; late or missing submissions censored at the deadline day; observed days identical
  to the A7 fit so effort predictions are compared on the same days (asserted in `scripts/34`). A grid
  control (`scripts/35`: v2 EXP on v3's coarser grid) separates the grid effect (−9 millinats/day) from the
  effect of explaining submission (−81). Fitted h = 0 and λ_s at the grid's top edge: grids to be widened.
- **D-060 (2026-11-09) — v3b: background activity (prereg A10).** Background level distribution per
  module and weekday class (τ mod 7) estimated on the days after an early submission in the FIT windows
  (add-half smoothing; no free parameter); per-student mixing weight ω ∈ {0, 0.25, 0.5, 0.75, 0.9}; the
  agent's plans ignore background days and the cumulative state still counts all observed effort (an
  approximation: background clicks are counted as progress). λ_s fixed at 3,000 and h ∈ {0, 3·10⁻⁴, 3·10⁻³}
  to keep tables at the v3 size. The mixture is computed with logaddexp (ω = 0 and ω = 1 exact).
  Grid values may now be listed explicitly in configs (`kind: values`).
- **D-061 (2026-11-09) — Controls for the v3b present-bias signal (A11, A12).** The v3b QHN advantage was
  first suspected to be a reward-to-cost scale artefact (c fixed, β < 1 rescales future value). Control
  EXPc (c ∈ {0.001, 0.003, 0.01, 0.03}, coarser δ/f/λ; 20,160 θ, larger than QHN's 12,960 so the grid does
  not favour QHN) and a population-level recovery in the fitted DDD regime (1,500 students per generating
  model, 6 windows, odd/even split, 1,000 bootstrap resamples). Decision rule fixed in A11 before running.
  A12 frees c for QHN as well (14,400 θ). All of this is exploratory: A11 was written after seeing the
  QHN advantage; a confirmatory test needs new data (e.g. another OULAD-like dataset or a later cohort).
- **D-062 (2026-11-09) — Deterministic drift aggregation.** Re-running `scripts/36_drift.py` changed
  `results/drift.json` in the 15th digit (Polars' parallel group-by summation). Aggregation now uses NumPy on a
  sorted frame; two consecutive runs are byte-identical.
- **D-063 (2026-11-09, session 5) — Frozen joint model for the confirmatory-style checks (A13).** Grids,
  background estimation and controls of A10–A12 are kept unchanged for A13.1–A13.5; new code only adds
  the hyperbolic joint agent (re-plans every day; k grid geometric 0.003–3 plus 0; same sizes as EXPc) and
  filters (`--models`, `--presentations`) for the cohort refits (2013B+2013J vs 2014B+2014J; CCC has no 2013
  presentation, hence 13 module-cohorts).
- **D-064 — External data: Hyndman & Bisin (2026), ResearchBox 3063 (CC BY 4.0).** Raw files are downloaded by
  `scripts/45_hb_download.py` (size and MD5 checked) into `data/raw/hyndman_bisin/` (gitignored); only the data
  files are read (`python -I`), no code from the archive is run. The Main Study participant file of session 2
  contains both sessions (de-duplicated: 124 participants). Days are indexed from the session end (19:00 or
  17:00), late work is modelled for 4 days; pages per day are the effort unit (no cap: up to a whole task);
  money per completed page = $0.20 × correctly found errors per completed page among NoDeadlines participants of
  the same study ($1.15 Main, $0.99 Supplemental). Grids (`configs/hb.yaml`) were committed before fitting.
- **D-065 — Calibrated test for nested models (A15, post hoc).** "Which model wins" recovery criteria cannot be
  met by nested models under the simpler truth (the larger model wins about half of the null replications); the
  A15 parametric bootstrap gives a calibrated p-value instead. Pooled test: per-study null draws summed after a
  fixed random pairing.
- **D-066 — Demo uses the joint model** (`demo.analyse_joint`): prior = fitted v3b population of DDD, background
  distribution of DDD, θ restricted to the prior's support; the effort-only analysis stays below it.
- **D-067 (2026-11-09) — Title updated (choice delegated by Mohammed, D-050):** "What Daily Study Logs Can and
  Cannot Reveal About Procrastination: Effort, Submission and Present Bias in 27,769 Course Enrolments". The
  paper is restructured around one argument (effort alone does not identify present bias; the decision to
  submit does, under functional-form assumptions; tests as severe as the data allow).
- **D-068 (2026-11-09) — A17: free submission precision; memory-lean EB helpers.** With h = 0 the submission
  logit of the β-δ joint agent is λ_s·β·(δ^τ R − δ G), so β and λ_s are confounded in the submission decisions;
  since λ_s was fixed (3,000) in v3b and EXPc, A17 (prereg, written before fitting) refits both agents with λ_s
  free on {30, 100, 300, 1,000, 3,000} and c free, h = 0 (EXPcs 24,000 θ; QHNcs 25,200 θ), and A17.2 re-runs the
  fitted-regime recovery of β with λ_s free. The first run was killed by the memory limit (14 GB on FFF);
  `posterior` and `posterior_predictive_ll` now work in blocks of 1,000 units, `npmle` exponentiates in place and
  step 33 frees each table as soon as it is used. Results are identical (checked to 0.0 absolute difference on
  random inputs; per-row operations), so cached modules of the interrupted run were kept.
- **D-069 (2026-11-09) — The demo and the joint-model downstream analyses use the A17 agents.** After A17, the
  free-precision agents (QHNcs, EXPcs) replace the v3b agents in the demo (`demo.analyse_joint(..., specs=...)`) and
  in the re-run of predictive validity (step 56, A17.6) and interim deadlines (step 57, A17.7). The v3b results
  (steps 44, 47) are kept and reported as the fixed-precision versions.
- **D-070 (2026-11-10) — A18: grid-range control; the wide-grid comparison is the primary number.** Audit finding:
  the effort choice of the β-δ agent is that of an exponential agent with c/β, f/β and λβ, so the QHNcs grid reached
  values outside the EXPcs grid. Prereg A18 (written before running): off-grid simulations (step 58) and an
  exponential agent on a superset grid (EXPw, `configs/models_v3bcsw.yaml`, 76,800 θ). The likelihood matrix does
  not fit in memory at that size, so step 33 has a `--stream` mode (`stopfit.loglik_stream`, policy tables computed
  and consumed in chunks of θ; unit-tested against the in-memory path). QHNcs − EXPw replaces QHNcs − EXPcs as
  the reported advantage; the same control on the external experiment (`configs/hb_wide.yaml`) replaces the
  original external numbers whatever they are, the originals being reported next to them.
- **D-071 (2026-11-14) — A19: independent descriptive replication on ISILA.** The ISILA xAPI dataset (Zenodo, CC BY 4.0)
  has timestamped submissions but no deadlines, so it can test only the descriptive claim. Activity excludes the
  submission events and every event on the submitted object; page views only is reported as the conservative figure.
  Raw file in `data/raw/isila/` (gitignored), aggregates only in `results/`.
- **D-072 (2026-11-14) — A20: how sophistication is tested.** A sophisticated agent necessarily plans with its own
  noisy future policy, whereas the primary naive agents plan with a max. To isolate awareness of present bias, the
  sophisticated agent (`plan: soph`) is compared with a naive agent that also plans over its own noise
  (`plan: soft`), and with an exponential agent with the same plan; the max-planning agents remain primary because
  they fit better (QHNsoft − QHNcs < 0). The belief about future selves includes the weekday bias and excludes the
  background process, like every other plan in the joint model. The deadline-day value of the `soft` plan now also
  excludes the background mixture (it previously read the mixed policy; no committed result used `soft` with background).
- **D-073 (2026-11-17) — Experiment 3: submission features censored at the cutoff.** The black-box features
  `mean_lateness` and `share_not_submitted` used the final submission status of pre-cutoff windows, so 1,067 of
  69,411 windows (1.5 %; submissions 4–198 days late) carried information from after day 100. They now use only
  submissions made before the cutoff (unit test). Steps 10, 44 and 56 were re-run: the black-box AUC moves from
  0.819 to 0.817; the interpretable models and every verdict are unchanged (they never used submission dates
  after the cutoff: late submissions are censored at the deadline in the joint model).
- **D-074 (2026-12-13) — Mohammed: Claude works on the project again; simpler paper.** After a week in which Mohammed
  planned to redo everything himself (tutor mode, `docs/plan_mohammed.md`, now removed), he decided to continue the
  project as before, with one requirement: it must stay simple and credible for a high-school student. The paper was
  rewritten as a 10-page version in plain language and first person (four findings: the rush is towards submission,
  replicated in two other datasets; effort alone cannot reveal present bias; the hand-in decision makes it measurable,
  with the advantage that shrank under controls; naive rather than sophisticated, and the randomized test). The
  table of controls uses plain labels; two macros express the advantage as a probability ratio. Internal notes were
  removed from the bibliography. Nothing in `results/` changed.
- **D-075 (2026-12-23) — Two overstatements corrected in every public text.** (1) The papers said that all analyses were
  pre-registered. They were not: Experiment 3 and Experiment 5 were declared exploratory from the start, and the first
  alignment of effort on the hand-in day in OULAD (step 28, part a2) and the data-design simulation (step 23) have no
  entry in `prereg/hypotheses.md`. The two replications of the hand-in peak (A14.4, A19) and the controls (A11, A12,
  A17, A18) were registered before they were run. Amendment A3 was committed together with the v1 fits it concerns. (2)
  27,769 (and 25,054, 26,637) count enrolments, not students: 25,039 distinct students. No result changed.
- **D-076 (2026-12-23) — Public repository.** The README was rewritten for a first-time reader; the detailed list of results moved to
  `docs/all_results.md` (generated by step 15). MIT licence for the code (already declared in `pyproject.toml`), CC BY
  4.0 for the paper and figures, `CITATION.cff`, and the compiled paper in `paper/akrasia.pdf` (step 61). Personal
  working files (outreach log, submission checklist, editor settings) were removed.
- **D-077 (2026-12-23) — Second reading of everything public.** Corrected in the paper: the share of early hand-ins behind the
  deadline-day dip (65 % of the on-time assignments of Figure 2, not 48 %, which is the share among all submitted
  ones); the failure prediction, now given as a gain over a coin toss (74 %) instead of a ratio of AUCs (90 %); row 4
  of the controls table, now explained; an agent without discounting "captures much less of the rush" (it does not
  produce none); the two experiment studies have the same size; only participants with imposed deadlines had early
  deadlines to miss. Figure 3 has plain labels, minus signs are typeset, Data Colada posts are cited by title. The
  short paper was rewritten in plain first person (2 pages) and now carries the AI statement. The demo shows one
  result, with the older effort-only models folded away. No result changed.
- **D-078 (2026-12-24) — The paper opens with Mohammed's own exam.** He wrote the account in French and asked for the
  introduction and conclusion to be built on it; every fact in it is his. It is an illustration, not evidence.
- **D-079 (2026-12-24) — Demo ready for a free web host.** `app/requirements.txt` (four packages), no Polars in the demo
  path, grids scored in chunks of 400 (peak memory 1 GB → 0.34 GB, outputs identical), effort-only part computed on demand.
- **D-080 (2026-12-24) — New demo.** Visitors draw their days instead of typing 35 numbers. The headline is now a comparison
  with real assignments (`scripts/62_demo_reference.py`, share of effort in the last 3 days), because one assignment
  is not enough for the model: it gave 89 % present bias to a student who did nothing at all. The model's reading comes
  second, on request, with "cannot tell" between 35 % and 65 %. The effort-only models and simulated schedules left the
  page; their code and tests stay. Hosted at https://akrasia-demo.streamlit.app.
