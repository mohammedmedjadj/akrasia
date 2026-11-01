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
- **D-014 (2026-11-01) — 95 % CI in Figure 1** = mean ± 1.96 SE over (student, window) pairs. Pairs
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
