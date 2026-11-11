# Improvement plan (session 4, 2026-11-09)

Goal set by Mohammed: denser, more complete, more correct, deeper technical content before any
publication (publication gate, D-037). This file is the brainstorm, the priorities and the
organisation of the work. Status is kept in `PROGRESS.md`; decisions in `DECISIONS.md`.

## 1. Audit first: what could be wrong?

| Area | Question | How checked | Status |
|---|---|---|---|
| Experiment 4 | Simulated interim deadlines *lowered* completion of present-biased agents (H4a not supported), against O'Donoghue & Rabin's intuition. Bug or mechanism? | Sweep over (β, λ, f) with the simulator: with low choice noise, interim deadlines raise the reward of present-biased agents as theory predicts; with noise, splitting a concave reward into separate deadlines penalises every agent (also β = 1). The fitted population is noisy, so the average effect is negative. | Mechanism, not a bug → decomposition analysis (§3.1) |
| Deadline-day dip | Agents put the rush peak on the deadline day; students work less on the deadline day than the day before. | Current OU policy: TMA cut-off at 12:00 noon UK time with a grace period to 23:59 (policy effective July 2025; the 2013–2014 rule is not verified). 48 % of submissions are made before the deadline day. A half-day or post-submission day is not a choice the agents model. | Module-level deadline-day term (§3.4, prereg A8) |
| Stakes | Every window gets the same normalised reward, but assessment weights range from 0 % to 35 % (all of GGG's TMAs and CMAs weigh 0 %). | Descriptive analysis of effort vs weight within module. | §3.5 |
| Effect sizes | Model differences are a few millinats/day. Is that small or large relative to what is predictable at all? | Flexible predictive ceiling (§3.6). | |
| Reliability | Are fitted parameters stable traits? Recovery says individual β is not identifiable, but this was never checked on real data. | Split-half (odd vs even windows) reliability on real data vs model-implied reliability (§3.2). | |
| Theory | *Why* is β not identifiable? Heidhues & Strack (2021) prove that present bias is not identified from timing alone without restrictions on costs. | Fisher information geometry (§3.3). | |

## 2. Brainstorm: ways to make the work deeper (all ideas, not all for now)

**Identification and measurement**
- Fisher-information geometry of (β, δ, f, λ); minimum detectable β with n windows (analytic
  counterpart of the data-design simulation).
- Split-half and test–retest reliability of parameters (psychometric standard for "trait" claims).
- Choice data that would identify present bias: commitment (self-set deadlines), preference
  reversals, submission timing as a stopping decision (Heidhues & Strack's setting), varying stakes.
- Finer effort scale (more than 4 levels) or per-student effort normalisation.

**Model structure**
- Deadline-day availability (noon cut-off / post-submission).
- Stakes: reward scaled by assessment weight; weight-0 assessments as a natural control.
- Soft deadlines (29 % late submissions): reward decays after the deadline instead of a hard stop.
- Latent engagement states (hidden Markov model with deadline-dependent transitions) as a
  descriptive competitor; learning/fatigue across windows (parameter drift within a presentation).
- Mixture of agent types within a module (latent classes) instead of one model per module.
- Exam windows (final exam) and between-module carry-over.

**Benchmarks and validation**
- Predictive ceiling: flexible model of daily effort (gradient boosting on day-level features).
- Posterior predictive checks of more statistics (run lengths, start day, weekly pattern by τ).
- External validity: Zhang & Ma environment remains non-identifiable; Chebolu & Dayan modelled the
  same task with RL — compare once their code is public.

**Interventions (simulation)**
- Mechanism of the interim-deadline effect: commitment benefit vs noise × concavity penalty.
- Deadline schedules that are robust to noise (e.g. milestones without splitting the reward).

## 3. Plan for this session (priority order)

1. **Exp 4 mechanism** (simulation, exploratory): phase diagram of the S2 − S0 change in mean reward
   and completion over β × λ at the population median f; decomposition into a commitment effect and
   a split penalty (β = 1 agents isolate the penalty). → `scripts/25_exp4_mechanism.py`.
2. **Split-half reliability** (real data + model-implied benchmark). → `scripts/26_reliability.py`.
3. **Identification geometry** (simulation/analytic). → `scripts/27_identification.py`.
4. **Deadline-day term** (new fit variant `dday`, prereg A8) and **stakes** descriptive analysis.
   → `scripts/28_deadline_stakes.py`, `scripts/07_fit.py --variant dday`.
5. **Predictive ceiling** → `scripts/29_ceiling.py`.
6. Paper: new subsections with generated numbers, figures, limitations; review pass; README.

## 4. Organisation

- One script per analysis, resumable, writing `results/<name>.json` and a figure; paper numbers
  only through `scripts/14_paper_numbers.py`.
- Pre-registration (A8) committed before any of the real-data analyses above is run.
- Background jobs ≤ 2 h, never two memory-heavy fits at the same time (D-053).
- Commit and push after each completed item.

## 5. Status at the end of session 4 (2026-11-09)

Done (all pre-registered as A8–A12 before the corresponding fits; numbers in `results/`):
- Audit: Experiment 4 explained (commitment benefit vs concave-split penalty), not a bug.
- Why β is not identified from effort alone: choice regime, Cramér–Rao bound, reliability (observed
  below model-implied), drift over a course.
- What the agents miss: the rush is a rush to the **submission**; ~half of daily activity is background
  study; a flexible predictor captures far more.
- Model v3/v3b (effort + submission + background): planning regime, much better submission timing,
  65 % of the effort loss recovered, individual β recovered at r ≈ 0.70 in the fitted regime.
- Exploratory present-bias signal under v3b that survives cost-scale controls (A11, A12) and is reliably
  recoverable in all 7 modules (0 % false alarms).

Plan for the next session (in order):
1. **Confirmatory test** of the present-bias signal. Every OULAD presentation has informed modelling
   choices, so the test needs new data (another learning-analytics dataset or a later cohort) or, at
   minimum, a discovery/confirmation split of presentations pre-registered before refitting from scratch.
2. Remaining effort–submission tension (done-state, background not counted as progress, drift).
3. Experiment 4 re-run on v3b populations; optimal deadline schedules in the planning regime.
4. Paper: once (1) is done, restructure around the joint model (v2 becomes the "effort-only" baseline).

## 6. Session 5 plan (2026-11-09 evening) — make the joint-model result as solid as OULAD allows

Critical review before starting (what a hostile reviewer would say now):
- "Your present-bias signal was found after many model changes (forking paths)." → frozen-model internal
  replication across cohorts (A13.3); external data search for a true confirmation.
- "β-δ wins against exponential, but would any decreasing-impatience function?" → hyperbolic control (A13.2).
- "Individual β recovered only in one module." → recovery in all modules (A13.1).
- "Does the parameter mean anything?" → predictive validity for failure/withdrawal (A13.4).
- "The simulator was run with the wrong (noise-regime) model." → Experiment 4 with v3b agents (A13.5).
- "The paper is an accumulation of analyses." → restructure around one argument: effort-only logs cannot
  identify present bias; modelling the decision to submit can.

Compute rule: one fit at a time (D-053); fits are queued in one background chain.

## 7. Session 6 (2026-11-10) — full audit after the A17 artefact

**Why an audit.** A17 showed that a fixed auxiliary parameter (the submission precision) had inflated the
present-bias advantage by a factor of two. One artefact of this kind makes others likely, so the whole joint-model
pipeline was re-read with one question: *which freedoms does the β-δ agent get implicitly that the exponential agent
does not get explicitly?*

**Method of the audit (reusable rule).** For each term of the choice rule, write the β-δ agent as an exponential agent
with transformed parameters, and list the transformed values its grid reaches. Any value outside the exponential
grid is a potential artefact and needs a control before the comparison is interpreted.
- Submission decision: log-odds λ_s·β·(…) → β is a submission precision (A17, done).
- Effort choice: λ(−C + βM) = λβ(−C/β + M) → β widens and refines the range of today's costs (c/β, f/β) and lowers
  the choice precision (λβ) beyond the exponential grid (A18.1–A18.2, pre-registered before running).
- The same holds in the external test on the randomized experiment (A18.3).
- On-grid recovery studies (A11, A17.3, A15's null) cannot detect such artefacts because the simulated truth lies on
  the grid; off-grid simulations are needed (A18.1).

**Search for confirmatory data (2026-11-10).** A true confirmation needs per-student daily activity, assessment
deadlines and submission times, untouched by model development. Checked and not usable: the KU Leuven clickstream
dataset (Tiukhova et al., 2026, Scientific Data: timestamped accesses, no deadlines or submission times), a Canvas
case-study dataset on Mendeley Data (figure-level data, University of Minnesota), a Moodle log dataset on IEEE DataPort
(one course, 152 students, deadlines not documented). None is cited in the paper. Until such data exist, the paper's
claims about present bias stay exploratory and say so.

**Second search (2026-11-11).** Two more candidates. (1) ISILA piloting xAPI dataset (Zenodo, DOI
10.5281/zenodo.18793674, CC BY 4.0; metadata read from the Zenodo API and the file inspected, then deleted): 183,945
timestamped events of 761 learners in 11 courses at 5 universities, including 6,045 "submitted" events — but no
assessment deadlines, so the agents cannot be fitted; it could support a descriptive replication of the rush to
submission only, which is left as future work. (2) ACcoding (Scientific Data, 2024, DOI 10.1038/s41597-024-03392-z):
programming submissions with timestamps; the article page could not be read from this environment, so whether exercise
deadlines are included is unverified, and it contains submissions rather than study activity. Neither is cited in the
paper. Conclusion unchanged: no open dataset found with daily activity, deadlines and submission times.

**Organisation.** `make freeprecision`, `make gridcontrol` and the wide-grid external runs are part of `make all`;
steps that take more than a few minutes are resumable per module (container restarts happened twice).
