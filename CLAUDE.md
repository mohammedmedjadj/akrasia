# CLAUDE.md — Akrasia: a computational model of procrastination

> This file is the complete specification for the Akrasia project. Read it fully before doing anything.
> It is written for Claude Code (cloud). The human owner is Mohammed, a French high-school senior
> (applying to US universities for Symbolic Systems). He communicates in French; code, comments,
> README and paper are in English. Talk to him in French, short and concrete.

---

## ⚠️ Working mode since 2026-12-06 — Mohammed's decision, overrides everything below

Mohammed writes **100 % of the code and 100 % of the paper himself**. He has a Kaggle certificate (basic Python and pandas).
Claude is only a **teacher, guide, planner and reviewer**:

- **Never** write project code, analysis scripts, figures or paper text for him, and never commit such files.
  Do not "fix" his code by rewriting it: point to the line, explain the error, give a hint, let him fix it.
- To teach a concept, show short generic examples on toy data that are **not** the exercise or the project task.
- Plan the work in small steps, set exercises, check his results (running his code to verify is fine), explain
  statistics and modelling in simple French, and say honestly when something is wrong or not yet good enough.
- Earlier sessions (2026-11-01 → 12-04) built a large AI-written version of the project (this branch: code,
  results, paper). It is **not** Mohammed's own work and must not be presented as such. It stays as a reference
  for ideas and for checking his numbers; his own project is built separately, by him.
- Setup: he works in **VS Code** with the Claude Code extension (this file is read automatically), Pylance and Ruff
  for live error underlining, and AI autocompletion switched off (`.vscode/settings.json`). His own code and notes go
  in the folder `mohammed/` only; nothing else in the repository is his. When he asks you to check his work, read
  his open file or the file he names, then answer with: what is right, the first thing that is wrong (line +
  why + a hint), and the next small step. One correction at a time. He has a Kaggle certificate: assume basic
  Python and pandas, explain anything beyond that.
- He redoes the whole project from A to Z himself. His plan, steps and checks are in `docs/plan_mohammed.md`;
  follow it, tell him which step he is on, and use the AI-built results only to check his numbers at the end
  of a step (never show him the AI code as a solution).

---

## 0. One-sentence summary

Akrasia fits four computational models of intertemporal choice (exponential, hyperbolic, naive β-δ,
sophisticated β-δ) to the day-by-day study activity of 32,593 real students (OULAD), validates the
inferred parameters against a lab-measured discount rate (Zhang & Ma, 2024), and uses the calibrated
"virtual students" as a simulator to test procrastination interventions — starting with interim
deadlines, whose best-known evidence (Ariely & Wertenbroch, 2002) failed replication in 2026.

**Plain-language pitch (use in README and demo):**
"I built 27,769 virtual students, each calibrated on a real student's daily study activity, and use
them as a flight simulator for motivation: to understand why we put things off, and to test what
actually helps before trying it on people."
(Mohammed's decision, 2026-11-01: use the number of student-presentations actually calibrated, generated
from `results/trajectory_counts.json`, not the 32,593 OULAD registrations.)

---

## 1. Non-negotiable rules

1. **Never fabricate results.** Every number, table and figure in the README, demo and paper must be
   produced by a script in this repo and saved under `results/`. The paper reads numbers from
   `results/*.json` / `results/*.csv`; never type a result by hand. If an experiment fails or gives a
   null result, report it as such.
2. **Never fabricate references.** Cite only the references in §12. Any other citation must be
   checked online first (title, authors, year, venue) and added to §12 with its URL. References marked
   `[UNVERIFIED]` must be verified before being cited in the paper.
3. **Separate measured from simulated.** Experiments 1–3 and the validation are measurements on real
   data. Experiment 4 is simulation. Never present a simulation as proof that an intervention works on
   humans.
4. **Raw data never goes into git.** `data/raw/` is gitignored. Processed data may be committed only if
   < 50 MB and with the OULAD CC BY 4.0 attribution.
5. **Reproducibility.** Fixed random seeds, `uv`/`pip` lockfile, one command per pipeline step
   (`make` targets or `scripts/NN_*.py`), all parameters in `configs/*.yaml`.
6. **Tests before results.** Parameter recovery and model recovery (§6.5) must pass before any model is
   fitted to real data.
7. **Pre-registration.** Before looking at the Zhang & Ma data or running Experiment 4 on real fits,
   write the hypotheses in `prereg/hypotheses.md` and commit it (the git timestamp is the record).
8. **Small commits, clear messages.** Commit after each working step. Never commit secrets or tokens.
9. **Compute budget.** The cloud VM has 4 vCPUs, 16 GB RAM, 30 GB disk, no GPU. Everything must run
   on CPU in reasonable time (target: full pipeline < 3 h). Use vectorized NumPy/JAX and precomputed
   policy tables (§6.4); keep peak memory under ~10 GB. Run anything longer than a few minutes in the
   background, in resumable chunks that save partial results to disk.
10. **Ask Mohammed only for decisions that are his** (scope cuts, naming, what to publish). Otherwise
    pick the reasonable default, note it in `DECISIONS.md`, and continue.
11. **Commit and push often.** The cloud VM is reclaimed after inactivity: anything not pushed to
    GitHub can be lost. Push at least after every completed checklist item.

---

## 2. Scientific background (what the paper builds on)

- **Procrastination as intertemporal choice.** Effort costs now, rewards come later. If the future is
  discounted, work is postponed.
- **Discount functions.** Exponential D(t) = δ^t (time-consistent). Hyperbolic D(t) = 1/(1+kt).
  Quasi-hyperbolic (β-δ): D(0) = 1, D(t) = β δ^t for t ≥ 1 (β < 1 = present bias).
- **Naive vs sophisticated** (O'Donoghue & Rabin, 1999). A naive agent believes its future selves will
  follow today's plan; a sophisticated agent anticipates its own future present bias. They predict
  different procrastination patterns.
- **Neural interpretation (debated).** McClure et al. (2004) linked immediate-reward valuation
  (β-like) to limbic regions and patient valuation (δ-like) to lateral prefrontal cortex. Kable &
  Glimcher (2007) argued for a single valuation system. The paper must present both and claim
  nothing neural from behavioral data.
- **Real-world link.** Zhang & Ma (2024): lab-measured hyperbolic discount rate correlates with real
  procrastination (r = 0.28, n = 84) on a self-paced semester task.
- **Interventions.** Lieder et al. (2019): AI-restructured incentives reduced procrastination in four
  experiments. Ariely & Wertenbroch (2002) reported that imposed, evenly spaced deadlines improve
  performance; Data Colada (posts 138–139) reports evidence of data tampering in both studies, and
  Hyndman & Bisin (2026, Psychological Science) failed to replicate Study 2. **Do not cite Ariely &
  Wertenbroch as evidence; cite it as the claim that is now open, with the replication and Data
  Colada.**
- **Closest prior structural work.** Bisin & Hyndman (2019, Games and Economic Behavior) estimated
  present bias of students from a field experiment with a stopping-time model. Akrasia differs by
  scale (32,593 students, daily trajectories), model comparison (4 models incl. naive vs
  sophisticated), external validation, and intervention simulation.
- **Known weak link.** Cormack et al. (2020), 73,608 submissions: submitting closer to the deadline
  predicts lower grades, but explains < 1 % of grade variance. → Do not promise grade prediction;
  predict withdrawal/failure (Experiment 3) and report honestly.
- **ML for theory discovery.** Peterson et al. (2021) used large-scale data and neural networks to
  discover decision theories. Experiment 5 follows this logic for the discount function.

---

## 3. Data

### 3.1 OULAD (main dataset)

- Kuzilek, Hlosta & Zdrahal (2017), *Scientific Data* 4:170171. License **CC BY 4.0** (attribution
  required in README and paper).
- 32,593 students, 7 modules (AAA, BBB, GGG social sciences; CCC, DDD, EEE, FFF STEM), 22
  presentations (2013B, 2013J, 2014B, 2014J).
- ZIP ≈ 44.6 MB; `studentVle.csv` ≈ 433 MB.
- **Download (tested on 2026-11-01):** the official Figshare record of the dataset (article 5081998)
  serves the ZIP directly:
  `curl -L -o data/raw/oulad.zip https://ndownloader.figshare.com/files/8606371`
  (file `anonymisedData.zip`, 46,750,706 bytes, 7 CSVs: studentAssessment, studentVle, assessments,
  courses, studentInfo, studentRegistration, vle). Verify the size, then unzip into `data/raw/oulad/`.
  Script it in `scripts/01_download.py` so every new session can re-download in seconds (the VM is
  reset between sessions; raw data is not in git).
- Note: `https://analyse.kmi.open.ac.uk/open_dataset/download` returns an HTML page, not the ZIP.
- If the download is blocked by the network, tell Mohammed that the cloud environment's network
  access must be set to "Full" (see the end of this file). Do not work around blocks.
- Tables and key columns:
  - `studentVle`: code_module, code_presentation, id_student, id_site, `date` (day relative to
    module start, can be negative), `sum_click` (clicks on that resource that day).
  - `vle`: id_site, `activity_type` (resource, oucontent, forumng, quiz, subpage, homepage, url, …).
  - `assessments`: id_assessment, `assessment_type` (TMA, CMA, Exam), `date` (deadline, day
    relative to module start; may be missing for exams), weight.
  - `studentAssessment`: id_assessment, id_student, `date_submitted`, is_banked, score.
  - `studentInfo`: demographics, `final_result` (Pass, Fail, Withdrawn, Distinction).
  - `studentRegistration`: date_registration, date_unregistration.
- Use Polars or DuckDB for `studentVle` (do not load with pandas defaults).

### 3.2 Zhang & Ma (2024) — external validation

- Paper: *Temporal discounting predicts procrastination in the real world*, Scientific Reports.
- Data, stimuli and analysis scripts announced on OSF: `https://osf.io/z548y/`.
- 84 students (main analysis), 7 h of research participation in 0.5 h units (14 units) over a
  109-day semester; procrastination measured as Mean Unit Completion Day (MUCD); lab discount rate k
  from a hyperbolic choice model with delays of 1–180 days.
- **Content verified on 2026-11-01** (OSF API: `https://api.osf.io/v2/nodes/z548y/files/osfstorage/`,
  walk folders recursively, each file has a `links.download` URL):
  - `FollowUpStudymatrixDf_finalpaper.csv` (194 participants × 81 columns) and
    `FollowUpStudymatrixDf_finalpaper_loose7Credit.csv` (93 participants who completed 7 h, 99 columns).
  - Per-student columns include `date list KeepSameDate` and `credit list KeepSameDate` (dates and
    credits of each completed session, stored as Python-literal strings such as
    `[datetime.date(2021, 1, 28), …]` → parse with `ast`/regex, never `eval`), `cumulative progress`
    (daily cumulative credits over the semester), `DiscountRate_lnk` (lab ln k), `estimateTau_DR`,
    `AcadeProcFreq_mean`, exclusion flags (`InterTemporalTask_alwayschoose1or2`,
    `InterTemporalTask_failattentioncheckmorethanonce`), questionnaire scores.
  - Also `final_paper_script.ipynb` (their analysis), MATLAB fitting code, `read_me.rtf`.
  - → **Full validation is possible**: daily completion trajectories + lab ln k per student.
  - Reproduce their exclusions (read their notebook and `SubjectExclusion.m`) so the sample matches
    the paper's n = 84 before comparing.
- **License:** the OSF project shows no license. Download it in each session with a script
  (`scripts/02_download_zm.py`) into `data/raw/zhang_ma/` (gitignored); do not commit it. Cite the
  paper and the OSF project.

### 3.3 Self-experiment data (N = 1)

- `data/self/worklog.csv` with columns: `date, task (ACT|DET|essay|other), minutes, deadline_date`.
- Mohammed fills it daily from November to January. Analysis in §9. Never commit personal free-text
  notes; numbers only.

---

## 4. Repository structure

```
akrasia/
├── CLAUDE.md                 # this file
├── README.md                 # pitch, figures, how to reproduce, attribution
├── DECISIONS.md              # every default chosen without asking, with reason
├── Makefile                  # make data / features / recovery / fit / compare / predict / simulate / validate / paper / app
├── pyproject.toml            # numpy, polars, duckdb, jax (cpu), scipy, scikit-learn, lightgbm, matplotlib, streamlit, pyyaml, pytest, numpyro (later)
├── configs/
│   ├── data.yaml             # windows, effort thresholds, filters
│   ├── models.yaml           # parameter grids and bounds
│   └── simulate.yaml         # intervention scenarios
├── data/
│   ├── raw/                  # gitignored
│   ├── processed/            # trajectories parquet
│   └── self/                 # worklog.csv
├── prereg/hypotheses.md
├── src/akrasia/
│   ├── data.py               # load + clean OULAD
│   ├── effort.py             # windows + effort discretization
│   ├── agents.py             # the four agents (§6)
│   ├── policy_tables.py      # precomputed choice probabilities on parameter grids
│   ├── fit.py                # grid MLE + local refinement
│   ├── compare.py            # held-out log-likelihood, model recovery
│   ├── predict.py            # Experiment 3
│   ├── simulate.py           # Experiment 4
│   ├── neural_discount.py    # Experiment 5 (JAX)
│   ├── validate_zm.py        # Zhang & Ma validation
│   ├── selfexp.py            # N = 1 analysis
│   └── plots.py
├── scripts/                  # 01_download.py … 10_figures.py, each calling src/
├── tests/                    # test_agents.py, test_recovery.py, test_effort.py
├── results/                  # metrics json/csv, one file per experiment
├── figures/
├── app/streamlit_app.py      # "Which procrastinator are you?"
└── paper/                    # main.tex, refs.bib, figures symlink
```

---

## 5. Building trajectories (Experiment 1 input)

### 5.1 Windows

- For each presentation, keep assessments of type TMA and CMA with a non-missing deadline.
- Sort by deadline. The window for assessment a starts the day after the previous assessment's
  deadline (or day 0 for the first one) and ends on a's deadline. Cap the window length at
  H_max = 35 days (keep the last 35 days). Drop windows shorter than 7 days.
- Keep a (student, assessment) pair only if the student was registered for the whole window
  (date_unregistration missing or > deadline).
- Index each day by τ = days remaining until the deadline (τ = H−1 … 0).

### 5.2 Effort levels

- Daily effort = sum of `sum_click` on study resources (`oucontent`, `resource`, `subpage`, `quiz`,
  `url`, `forumng`; exclude `homepage`) for that student and day. Record the exact list in
  `configs/data.yaml` and `DECISIONS.md`.
- Discretize into 4 levels e ∈ {0, 1, 2, 3}: 0 = no study clicks; 1/2/3 = tertiles of non-zero daily
  effort, computed **per module** (so levels are comparable within a module).
- Also store: submitted (bool), submission day relative to deadline, score.
- Output: `data/processed/trajectories.parquet` with one row per (student, assessment) and the effort
  sequence as a list, plus metadata.

### 5.3 Experiment 1 — the last-minute rush (descriptive)

- Figure 1: mean effort level as a function of τ, per module (one line per module), with 95 % CI.
- Figure 1b: clustering of individual trajectories (k-means on normalized cumulative-effort curves,
  k chosen by silhouette in [2, 6]); show cluster centroids ("steady", "late rush", "fade out", …).
  Name clusters only after looking at the centroids; record in `DECISIONS.md`.
- Report: share of total window effort spent in the last 3 days, by module.

---

## 6. The agents

### 6.1 Common environment

- Horizon H days, state = (τ days remaining, cumulative effort E ∈ {0, …, E_max}), E capped at
  E_max = 3·H_max.
- Daily action e ∈ {0, 1, 2, 3}; immediate cost C(e) = c · e² (convex; γ = 2 fixed).
- Terminal reward at the deadline: R(E) = 1 − exp(−E / κ_m), with κ_m = median total window effort
  in module m (fixed from data, not fitted). Reward is normalized to 1.
- Choice rule: softmax with inverse temperature λ over action values Q(e):
  π(e) = exp(λ Q(e)) / Σ_e' exp(λ Q(e')).
- Free parameters per model: 3 each, so the comparison is fair.

| Model | Discount | Free parameters | Fixed |
|---|---|---|---|
| EXP — exponential | D(s) = δ^s | δ, c, λ | — |
| HYP — naive hyperbolic | D(s) = 1/(1+k s) | k, c, λ | — |
| QHN — naive β-δ | D(0)=1, D(s≥1)=β | β, c, λ | δ = 1 (daily) |
| QHS — sophisticated β-δ | D(0)=1, D(s≥1)=β | β, c, λ | δ = 1 (daily) |

Fixing δ = 1 in the β-δ models is standard at daily horizons of a few weeks; record it in
`DECISIONS.md` and test δ = 0.999 as a robustness check.

### 6.2 Naive planner (EXP, HYP, QHN)

**Timing convention (identical for all models):** τ = 0 is the deadline day. The agent acts on days
τ = H−1, …, 0, and the reward R(E) is received on the deadline day itself, right after the last
action — so on the deadline day the reward is not discounted relative to that day's effort (this is
what produces the last-day rush).

On each day with τ days left and state E, the naive agent makes a plan from today's point of view,
with weights D(s) for s = 0 (today) … τ (deadline day), then executes only today's action and
replans tomorrow. Backward recursion over s = days ahead:

```
V_{τ+1}(E) = D(τ) · R(E)                                     # reward, seen from today
V_s(E)     = max_e [ −D(s) · c · e² + V_{s+1}(E + e) ]        for s = τ, τ−1, …, 1
Q_today(e) = −D(0) · c · e² + V_1(E + e)                     # if τ = 0: Q_today(e) = −c·e² + R(E + e)
π(e)       = softmax_λ( Q_today )
```

- For EXP this is time-consistent, so a single backward pass gives the policy for all τ.
- For HYP and QHN the plan must be recomputed for each τ (H passes of size H × E_max × 4 — cheap).
- QHN is exactly the naive planner with D(0) = 1, D(s ≥ 1) = β.

### 6.3 Sophisticated β-δ (QHS)

The agent knows future selves are present-biased and play softmax. Long-run value W (δ = 1):

```
# deadline day (τ = 0): reward received the same day, no present bias on it
Q_0(E, e)   = −c·e² + R(E + e)
π_0(e | E)  = softmax_λ( Q_0(E, ·) )
W_0(E)      = Σ_e π_0(e | E) · [ −c·e² + R(E + e) ]

# earlier days (τ ≥ 1)
Q_τ(E, e)   = −c·e² + β · W_{τ−1}(E + e)            # what today's self maximizes
π_τ(e | E)  = softmax_λ( Q_τ(E, ·) )
W_τ(E)      = Σ_e π_τ(e | E) · [ −c·e² + W_{τ−1}(E + e) ]   # long-run value, δ = 1
```

Sanity checks for the tests: with β = 1, QHS and QHN must give identical policies up to the
max-vs-softmax continuation difference (and identical as λ → ∞); with β = 1 and δ = 1, QHN must equal
EXP with δ = 1.

### 6.4 Precomputed policy tables (the key efficiency trick)

For a given module (κ_m, H) and a parameter triple θ, the policy π(e | τ, E; θ) does not depend on
the student. So:

1. Define a grid per model in `configs/models.yaml`, e.g. β or δ or k: 25 values; c: 20 values
   (log-spaced); λ: 12 values (log-spaced) → 6,000 θ per model.
2. For each module and each θ, compute log π(e | τ, E) once → array of shape [θ, H, E_max+1, 4].
   Store as float32 (memory check: per model per module ≈ 6,000 × 35 × 106 × 4 × 4 B ≈ 356 MB; if too
   large, reduce E_max by binning E or shrink the grid, and record it).
3. A student's log-likelihood for every θ is then a sum of table lookups along their trajectory →
   vectorized over all students at once.
4. Grid MLE per student (or per student-assessment, see §6.6), then optional local refinement with
   L-BFGS on transformed parameters (logit β, log c, log λ) starting from the grid optimum.

### 6.5 Recovery tests (must pass first)

- **Parameter recovery:** sample 1,000 θ per model from the grid's interior, simulate trajectories
  with the same number of assessments per student as real data (median), refit, report Pearson r
  between true and recovered parameter for each parameter. Target r ≥ 0.7 for β/δ/k and c. If a
  parameter is not recoverable, say so and consider fixing it.
- **Model recovery:** simulate from each of the four models, fit all four, compute the confusion
  matrix of which model wins (by held-out log-likelihood). Report it in the paper as is.
- Save to `results/recovery_params.json`, `results/recovery_models.json`, figure `figures/recovery.pdf`.
- Put a fast version in `tests/test_recovery.py` (small grid, 100 agents, loose threshold).

### 6.6 Fitting unit

- Primary: parameters per **student**, shared across that student's assessments in one presentation
  (more data per fit).
- Secondary (later, hierarchical model, §10): per student with module-level priors.

---

## 7. Experiments

### Experiment 2 — which virtual student fits best?

- Split each student's assessments: odd-indexed windows for fitting, even-indexed for testing
  (students with < 2 windows go to an "insufficient data" bucket, reported).
- Metric: held-out mean log-likelihood per day; also population totals and BIC on the full data.
- Output: share of students best fit by each model (with bootstrap 95 % CI), per module; paired
  comparisons of held-out log-likelihood. Figure 2.
- **Hypothesis H2 (pre-register):** QHN wins for the largest share of students.

### Experiment 3 — do three interpretable parameters rival a black box?

- Task: predict `final_result` ∈ {Withdrawn or Fail} vs {Pass or Distinction}.
- **No leakage:** use only windows ending before a cutoff day (default: day 100 of the module, record
  it), and only students still registered at the cutoff.
- Models:
  1. Logistic regression on the best model's fitted parameters (3 features) + module dummies.
  2. LightGBM on the same windows' raw daily effort aggregates (weekly sums, last-3-days share,
     submission lateness, number of active days) + module dummies.
  3. LightGBM on both.
- Metric: ROC AUC with 5-fold grouped cross-validation (group = presentation, or student if
  presentation grouping leaves too few folds). Report mean ± SD.
- Headline: AUC(1) / AUC(2) as "X % of the black box's performance with 3 interpretable numbers".
  Report even if low.

### Experiment 4 — do interim deadlines help? (headline, simulation)

- Use each student's fitted parameters (best-fitting model per student, or QHN for all as a
  sensitivity analysis).
- Scenarios (configs/simulate.yaml), all with the same total task and total reward:
  - S0: one deadline at day H (H = 35).
  - S1: two deadlines (reward split 50/50, each requiring half the work).
  - S2: three deadlines, evenly spaced.
  - S3: self-chosen deadlines (agent picks interim deadlines at τ = H; only meaningful for QHS).
- Outcomes per agent: probability of reaching ≥ 80 % of max reward, mean final reward, effort
  smoothness (share of effort in last 3 days before each deadline), long-run utility.
- Results by profile: β (or k) quintiles × model type. Figure 4: benefit of interim deadlines as a
  function of β.
- **Hypotheses (pre-register):** H4a interim deadlines raise completion for naive present-biased
  agents (β < 1); H4b little or no benefit for exponential agents; H4c benefit shrinks for
  sophisticated agents.
- **Observational check (indicative only):** compare modules/presentations in OULAD with different
  assessment spacing; describe, do not claim causality. State this limitation explicitly.
- **Optimal schedule (solution #2):** for each profile, search the number and placement of interim
  deadlines (grid over 1–4 deadlines × placements) that maximizes simulated completion. Output a
  lookup table `results/optimal_schedules.csv`.

### Experiment 5 — let the machine discover the discount function

- Replace D(s) in the naive planner with a learned monotone function: D(0) = 1,
  D(s) = exp(−Σ_{j≤s} softplus(w_j)) for s ≥ 1 (decreasing by construction), shared across students
  in a module; per-student c and λ.
- Make the planner differentiable: replace max with a soft-max (log-sum-exp with temperature
  annealed toward 0).
- Fit by gradient descent in JAX on the fitting windows; evaluate held-out log-likelihood vs the four
  parametric models.
- Figure 5: learned D(s) vs best-fitting exponential, hyperbolic and β-δ curves.

### Validation — Zhang & Ma (2024)

- Pre-register first (prereg/hypotheses.md): HV1 fitted β (QHN) correlates negatively with lab log k;
  HV2 fitted k (HYP) correlates positively with lab log k; HV3 fitted parameters correlate with MUCD.
- Adapt the environment: H = 109 days, action = number of units completed that day (0, 1, 2, 3+),
  E_max = 14 units, reward if all 14 units are done by the deadline.
- Fit per student; report Spearman correlations with 95 % bootstrap CI; compare to the paper's
  r = 0.28 between lab k and MUCD.

---

## 8. Solutions (deliverables beyond the paper)

1. **Demo — "Which procrastinator are you?"** (`app/streamlit_app.py`): the user enters, for one past
   deadline, how much they worked each day (0–3) over the last 2–5 weeks; the app fits the four models
   on that single trajectory using the precomputed tables (§6.4) with the population fit as a prior,
   shows the best model, the β (or k), a plain-language profile, a plot of their curve vs the model,
   and the simulated benefit of interim deadlines for their profile. Include a clear disclaimer: a
   single trajectory gives a rough estimate, not a diagnosis.
2. **Optimal deadline schedule** per profile (Experiment 4 table), shown in the demo.
3. **Korpus integration (design only for now):** write `docs/korpus_study_protocol.md` — a randomized
   study where consenting Korpus users get personalized interim milestones vs none. Users are minors:
   parental consent, anonymized data, opt-out at any time, review by a responsible adult (teacher or
   researcher) before launch. **Do not implement data collection on real users.**
4. **Teacher dashboard (prototype):** a script that takes an activity log in OULAD-like format
   (student, day, clicks; assessments, deadlines) and outputs, per assessment, the size of the
   last-minute rush and a suggested interim-deadline schedule. Document the expected CSV format.
5. **Self-experiment (N = 1):** `selfexp.py` fits the four models to Mohammed's worklog once at least
   2 deadlines are logged; outputs his β and a plot. Results stay private unless he decides otherwise.

---

## 9. The paper (arXiv preprint)

- LaTeX in `paper/`, arXiv-ready, ~10–14 pages + appendix. Suggested categories: q-bio.NC (primary)
  or cs.CY / cs.LG — check which categories Mohammed can post to (he has posted to arXiv before).
- Author: Mohammed Reda Medjadj (family name: Medjadj), independent researcher, France. Acknowledge any
  advisor only with their permission.
- Title: *What Daily Study Logs Can and Cannot Reveal About Procrastination: Effort, Submission and Present
  Bias in 27,769 Course Enrolments* (session 5, D-067; Mohammed delegated the choice; the number is the macro
  `\nUnits` generated from `results/`). Earlier: *…: Discounting Agents Calibrated on 27,769 Course Enrolments*
  (D-050) and *Akrasia: Calibrating Present-Biased Agents on Students' Daily Study Trajectories*.
- **Publication gate (Mohammed's decision, 2026-11-01): the paper is NOT to be published with the
  first-version results. The model must be improved first** (see PROGRESS.md, "Model improvement plan").
- Structure:
  1. Abstract (≤ 200 words, numbers from results/).
  2. Introduction — akrasia, procrastination as intertemporal choice, the open status of interim
     deadlines after the 2026 failed replication, contributions (bullet list).
  3. Related work — §2 references.
  4. Data — OULAD, windows, effort levels, filters (with counts at each step).
  5. Models — §6 with equations; recovery results.
  6. Experiments 1–5 and validation — methods + results, each with its figure.
  7. Discussion — what the parameters mean; the neural debate (McClure vs Kable & Glimcher) as
     interpretation only; implications for deadline design.
  8. Limitations — clicks ≠ effort; observational data; non-random schedules; OULAD population (UK
     distance learners, 2013–2014); simulation ≠ intervention evidence.
  9. Ethics — open anonymized data; Korpus study only with consent protocol.
  10. Conclusion; data/code availability (GitHub URL, OULAD CC BY 4.0 attribution).
- Every figure: vector PDF, readable in grayscale, axis labels with units, caption that states the
  takeaway.

---

## 10. Extensions (after the first version)

- Hierarchical Bayesian version (NumPyro): student parameters drawn from module-level distributions;
  posterior predictive checks.
- Effort cost heterogeneity by resource type.
- Add an "uncertainty about task difficulty" model (in the spirit of Jagga & Srivastava, 2021) as a
  fifth competitor.
- Prepare a CogSci-style short paper (6 pages) from the main results.

---

## 11. Schedule and checklists

### Day 1 — Data
- [x] Literature check: search Google Scholar / Semantic Scholar for "OULAD" + "present bias" /
      "quasi-hyperbolic" / "temporal discounting" / "procrastination model"; write findings in
      `docs/literature_check.md`. If someone already fitted β-δ agents to OULAD, tell Mohammed.
- [x] Repo scaffold (§4), pyproject, Makefile, configs, .gitignore.
- [x] Download OULAD (§3.1); verify file sizes and row counts; save counts to `results/data_counts.json`.
- [x] Build trajectories (§5); save parquet; filter counts at each step.
- [x] Experiment 1 figures.
- [x] Write `prereg/hypotheses.md` (H2, H4a–c, HV1–3), commit and push — before touching the Zhang & Ma data.
- [x] Download Zhang & Ma data (§3.2), parse the trajectories, reproduce their n = 84 sample.

### Day 2 — Agents
- [x] Implement the four agents (§6.2–6.3) with unit tests (sanity: β = 1 naive = exponential with δ = 1;
      higher c → less effort; higher λ → more deterministic).
- [x] Policy tables (§6.4).
- [x] Parameter recovery + model recovery (§6.5). Stop and report if recovery fails.

### Day 3 — Fitting
- [x] Fit all four models to all students (§6.6).
- [x] Experiment 2 + Figure 2.

### Day 4 — Prediction and validation
- [x] Experiment 3.
- [x] Zhang & Ma validation.
- [x] Experiment 4 first pass (S0–S2).

### Day 5 — Publish
- [x] README (pitch, Figure 1, Figure 2, how to reproduce, CC BY 4.0 attribution).
- [x] Streamlit demo (solution 1).
- [x] Paper draft: introduction, methods, results of Experiments 1–3.

### November → December
- [x] Experiment 4 complete + optimal schedules.
- [x] Experiment 5.
- [x] Hierarchical model.
- [x] Korpus protocol, teacher dashboard prototype, self-experiment analysis script.
- [x] Full paper; internal review pass (§13); send to Mohammed for reading. (Paper and review log in the repo; publication gate still Mohammed's decision.)
- [ ] Mohammed sends the preprint for feedback (Wei Ji Ma, Falk Lieder) and submits to arXiv.

(Status on 2026-11-14: every item above is done except the last one, which is Mohammed's. Details and later work — model v2/v3, controls A8–A20 — are in PROGRESS.md.)

---

## 12. Verified references

Checked on 2026-11-01 unless marked otherwise.

- Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset.
  *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171 — CC BY 4.0.
- Zhang, P. Y., & Ma, W. J. (2024). Temporal discounting predicts procrastination in the real world.
  *Scientific Reports*, 14, 14642. https://doi.org/10.1038/s41598-024-65110-4 —
  https://pmc.ncbi.nlm.nih.gov/articles/PMC11199680 — data: https://osf.io/z548y/ (first author's
  initials corrected from "S." via Crossref, 2026-11-01)
- O'Donoghue, T., & Rabin, M. (1999). Doing it now or later. *American Economic Review*, 89(1),
  103–124. https://doi.org/10.1257/aer.89.1.103
- McClure, S. M., Laibson, D. I., Loewenstein, G., & Cohen, J. D. (2004). Separate neural systems
  value immediate and delayed monetary rewards. *Science*, 306(5695), 503–507.
- Kable, J. W., & Glimcher, P. W. (2007). The neural correlates of subjective value during
  intertemporal choice. *Nature Neuroscience*, 10(12), 1625–1633. https://doi.org/10.1038/nn2007
  (verified via Crossref 2026-11-01)
- Ariely, D., & Wertenbroch, K. (2002). Procrastination, deadlines, and performance: Self-control by
  precommitment. *Psychological Science*, 13(3), 219–224. https://doi.org/10.1111/1467-9280.00441
  **Cite only as a contested claim. Crossref lists the article as RETRACTED (checked 2026-11-01).**
- Hyndman, K., & Bisin, A. (2026). Replication of Ariely & Wertenbroch (2002), Study 2.
  *Psychological Science*, 37(8), 557–571. https://journals.sagepub.com/doi/full/10.1177/09567976261460772
- Data Colada [138] and [139] (2026). https://datacolada.org/138 — https://datacolada.org/139
- Bisin, A., & Hyndman, K. (2020). Present-bias, procrastination and deadlines in a field experiment.
  *Games and Economic Behavior*, 119, 339–357. https://doi.org/10.1016/j.geb.2019.11.010 (year
  corrected from 2019 via Crossref, 2026-11-01). NBER WP 19874: https://www.nber.org/papers/w19874
- Lieder, F., Chen, O. X., Krueger, P. M., & Griffiths, T. L. (2019). Cognitive prostheses for goal
  achievement. *Nature Human Behaviour*, 3, 1096–1106.
  https://re.is.mpg.de/publications/liederetal2019prostheses
- Peterson, J. C., Bourgin, D. D., Agrawal, M., Reichman, D., & Griffiths, T. L. (2021). Using
  large-scale experiments and machine learning to discover theories of human decision-making.
  *Science*, 372(6547), 1209–1214. https://cocosci.princeton.edu/papers/peterson2021-science.pdf
- Cormack, S. H., Eagle, L. A., & Davies, M. S. (2020). A large-scale test of the relationship between
  procrastination and performance using learning analytics. *Assessment & Evaluation in Higher
  Education*, 45(7), 1046–1059. https://doi.org/10.1080/02602938.2019.1705244 —
  https://sure.sunderland.ac.uk/11813
- Jagga, S., Srinivasan, N., & Srivastava, N. (2021). Modeling procrastination as rational
  metareasoning about task effort. Manuscript.
  https://www.cse.iitk.ac.in/users/nsrivast/jagga_procrastination_2021.pdf (title and three authors
  verified from the PDF on 2026-11-01; venue not found in Crossref/OpenAlex/eScholarship — cite as a
  manuscript; year from the file name)
- Howard, E. et al. (2025). ouladFormat: preparing OULAD for analysis. arXiv:2501.08366.
  https://arxiv.org/html/2501.08366v2

Volume, issue and page numbers not shown on the source pages above (McClure 306(5695), O'Donoghue &
Rabin page range, Ariely & Wertenbroch 13(3), Lieder page range, Peterson 372(6547)) were written from
memory: confirm each one against the DOI page when building `paper/refs.bib`.

**Update 2026-11-01 (during the build of `paper/refs.bib`):** McClure 306(5695) 503–507,
O'Donoghue & Rabin 89(1) 103–124, Ariely & Wertenbroch 13(3) 219–224, Lieder 3(10) 1096–1106 and
Peterson 372(6547) 1209–1214 confirmed via Crossref. References added after verification (Crossref /
OpenAlex metadata, see `docs/literature_check.md`):

- Heidhues, P., & Strack, P. (2021). Identifying present bias from the timing of choices. *American
  Economic Review*, 111(8), 2594–2622. https://doi.org/10.1257/aer.20191258
- Chebolu, S., Zhang, P., Ma, W. J., & Dayan, P. (2026). Now or later: A reinforcement learning model
  of behavioural delay. PsyArXiv. https://doi.org/10.31234/osf.io/a6nz8_v1
- Chebolu, S., & Dayan, P. (2024). Optimal and sub-optimal temporal decisions can explain
  procrastination in a real-world task. PsyArXiv. https://doi.org/10.31234/osf.io/69zhd
- Loewenstein, Y., Prelec, D., & Seung, H. S. (2026). Stochastic procrastination and optimal task
  division. openRxiv. https://doi.org/10.64898/2026.09.05.749376
- Hyndman, K., & Bisin, A. (2026). ResearchBox 3063: Replication of Ariely and Wertenbroch (2002) —
  data, code and materials. https://researchbox.org/3063 — DOI 10.5281/zenodo.19901824 — CC BY 4.0
  (metadata verified via the Zenodo API, 2026-11-09). Used for the external test (prereg A14).
- López-Pernas, S., Jovic, J., Conde, M. A., Yordanova, T., Jovanovic, J., Elmoazen, R., Georgiev, A., Konstantinov, O.,
  Pavlović, O., Riego del Castillo, V., Rodríguez-Sedano, F. J., Grujic, A., Ivanova, M., & Saqr, M. (2025). ISILA
  Piloting curated xAPI dataset. Zenodo. https://doi.org/10.5281/zenodo.18793674 — CC BY 4.0 (metadata verified via the
  Zenodo API, 2026-11-14). Used for the independent descriptive replication (prereg A19).
- Izourane, F., Bella, B., Ardchir, S., Ounacer, S., & Azzouazi, M. (2026). Decoding online student
  behavior and procrastination using clustering and predictive analytics. *iJOE*, 22(7).
  https://doi.org/10.3991/ijoe.v22i07.61225

---

## 13. Quality gate before telling Mohammed something is "done"

- `make all` runs from a clean clone (with data in `data/raw/`) without manual steps.
- `pytest` passes.
- Every number in README/paper traced to a file in `results/`.
- Figures open and are legible.
- A fresh-eyes review: re-read the paper as a skeptical reviewer (overclaiming? missing limitation?
  leakage in Experiment 3? simulation presented as evidence?) and fix what is found. Log the review in
  `docs/review_log.md`.
- Short French summary to Mohammed: what was done, the key numbers, what failed, what's next.

---

## 14. Cloud environment notes

- Runs in Claude Code cloud sessions on GitHub repo `akrasia`. VM: 4 vCPUs, 16 GB RAM, 30 GB disk,
  no GPU; reset between sessions (re-download data with the scripts; push everything).
- Network access of the environment must be **Full** (the default "Trusted" level blocks Figshare and
  OSF). If a download fails with a network/proxy error, tell Mohammed in one line: "Dans claude.ai/code,
  règle l'accès réseau de l'environnement sur Full."
- Install Python dependencies from `pyproject.toml` at the start of each session (PyPI is reachable).
- Commands time out after 2 minutes by default (10 max, then up to 30 more in the background): run
  long jobs in the background in resumable chunks.
- The container is often restarted when the session goes idle, which kills background jobs: for anything longer than
  a few minutes, launch it with `nohup` in resumable form and keep waiting in the foreground (until-loops of under
  10 minutes) rather than ending the turn. Steps 53, 54, 58 and 60 resume from their results file and fits from
  `data/cache`; `make fresh` forces a recomputation.
- To start a later session: read CLAUDE.md, PROGRESS.md and DECISIONS.md, then continue at the next
  unchecked item of §11.
