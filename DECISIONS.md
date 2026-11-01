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
