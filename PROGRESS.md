# PROGRESS.md

How to resume in a new session: read `CLAUDE.md`, this file and `DECISIONS.md`; then

```bash
uv sync --extra jax --extra app --extra bayes
make data features exp1 zm_data      # re-downloads raw data (seconds) and rebuilds Day-1 outputs
make fit                             # ≈ 30 min (model v2), needed by everything downstream (data/cache/)
uv run pytest -q
```

Key numbers: `docs/all_results.md` (generated) and `results/`. The current paper is `paper/akrasia.pdf` (10 pages,
December 2026), cleared for a preprint by Mohammed. The sections below are a dated log: older ones describe earlier versions.

## State on 2026-11-01 (end of the second working session)

### First version (v1) — done, archived in `results/v1/`, Appendix A of the paper
All CLAUDE.md §11 items of Days 1–5 and November–December were run once with the first model
(β-δ with δ = 1, no weekday bias, per-student MLE). H2 contradicted; agents worse than a trivial
baseline; posterior predictive check showed why (δ = 1 ⇒ jump only on deadline day).

### Model v2 — done (prereg amendments A4–A6, DECISIONS D-038–D-047)
- [x] β-δ agents with free daily δ; weekday logit bias b(τ mod 7) for all agents; empirical-Bayes
      hierarchical estimator as primary; fifth competitor URG (urgency, no discounting).
- [x] Recovery v2 (OULAD and Zhang & Ma environments, URG, post-fit population recovery):
      individual discount parameters and per-student model labels are NOT identifiable; f and λ are;
      population-level comparison works except EXP vs HYP, and present bias vs exponential discounting
      is not reliably separable even at the population level (BBB).
- [x] Fits: main + ablations (no bias; δ = 1) + URG, all 27,769 student-presentations.
- [x] Experiment 2 (population level): H6 (weekday bias) and H7 (free δ) supported; H5 (QHN > EXP)
      contradicted but uninformative; URG much worse ⇒ discounting needed; agents beat a pooled
      per-student baseline.
- [x] Experiment 3: 3 EB parameters ≈ 90 % of the black box's AUC.
- [x] Zhang & Ma validation: recovery fails in that environment ⇒ HV1–HV3 uninterpretable.
- [x] Experiment 4 (simulation, population-sampled agents).
- [x] Experiment 1 extras: student-cluster bootstrap CIs, clicks by resource type, submission timing.
- [x] Grid adequacy (L-BFGS refinement).
- [x] Experiment 5 with weekday bias — see `results/exp5_summary.json` (key
      `heldout_ll_per_day_parametric_eb_same_units`; if absent, run `make exp5`).
- [x] Generative PPC (`results/ppc_summary.json`): v2 agents reproduce the weekly cycle and a ramp,
      under-predict its height (last 3 days ≈ 0.71 vs 0.85) and miss the deadline-day dip; URG fails.
- [x] c sensitivity (`results/c_sensitivity.json`): held-out fit barely changes, but the share of
      present-biased students depends on the fixed c (another sign of non-identifiability).
- [~] NumPyro parametric hierarchical model (`results/numpyro_hier.json`): EXP on GGG and AAA only,
      3 independent 200-student subsamples each (D-056). Estimates move with the subsample (GGG median δ
      0.38–0.57, AAA 0.78–0.86); EB lies within the AAA range, below the GGG one. QHN was too slow on the
      VM (stopped) — backlog.
- [x] Paper rewritten for v2 (identifiability-centred), numbers generated, v1 in an appendix.

### Session 3 (2026-11-02) — done
- [x] Title chosen (D-050): "What Daily Study Logs Can and Cannot Reveal About Procrastination: Discounting
      Agents Calibrated on 27,769 Course Enrolments".
- [x] Submission-aware robustness (prereg A7, `results/subtrunc_summary.json`): all v2 conclusions hold;
      the deadline-day dip shrinks but remains.
- [x] Data-design study (`results/data_design.json`, Figure 6, 3 replicates): individual β is not
      recoverable even with 48 windows per student; population-level detection of present bias needs
      ≈ 24 windows (OULAD median: 6).
- [x] CogSci-style short paper `paper/cogsci/main.tex` (+ `paper/akrasia_cogsci_overleaf.zip`).

### Session 4 (2026-11-09) — audit and deepening (plan: `docs/improvement_plan.md`, prereg A8)
- [x] Exp 4 mechanism (`results/exp4_mechanism.json`, Figure 7): interim deadlines help only precise,
      low-start-cost present-biased agents; splitting a concave reward penalises noisy agents. Not a bug.
- [x] Choice regime: 40–69 % of each fitted population would never find working worth its start cost
      without choice noise; ≤ 1.9 % lies where β is identifiable.
- [x] Identification geometry (`results/identification.json`, Figure 8, `src/akrasia/identification.py`):
      Cramér–Rao bound for β — 5–9 windows for precise agents, 271–1,020 at the fitted regime.
- [x] Submission-aligned effort (`results/deadline_stakes.json`, Figure 10): effort peaks on the
      submission day; the deadline-day dip is a composition effect (no dip among pairs not submitted early).
      Stakes (assessment weight) have no effect once window length is controlled.
- [x] Predictive ceiling (`results/ceiling.json`): LightGBM with the same information beats the best agent
      by 42 millinats/day; the agent captures 23 % of the achievable gain.
- [x] Deadline-day term variant (`results/dday_summary.json`): null (term 0 in 4/7 modules, no gain).
- [x] Split-half reliability (`results/reliability.json`, Figure 9): observed below model-implied for
      every parameter, most for λ (0.41 vs 0.66) — parameters vary between assessments more than allowed.
- [x] Model v3 candidate (`docs/model_v3_submission.md`, `src/akrasia/stopping.py`, `stopfit.py`, prereg A9):
      agents that choose when to submit. v2 populations would submit > 1 week early in ≥ 95 % of windows
      vs 6 % observed. Recovery under a uniform prior: β not recovered (0.07). First real fit: populations
      move into the planning regime and submission timing is reproduced much better (TV 0.33 vs 0.88), but
      effort prediction drops by 81 millinats/day beyond the grid effect — one value function does not
      explain both clicks and submission (`results/v3_summary.json`, Figure 11).
- [x] v3b (prereg A10): background activity estimated on post-submission days; recovers 65 % of the v3
      effort loss (+59 millinats/day), ω ≈ 0.5 (half of daily activity is background), timing TV 0.43
      (`results/v3b_summary.json`, Figure 12).
- [x] Present bias under v3b (exploratory, A11–A12; `results/present_bias_v3b.json`,
      `results/recovery_v3b_fitted.json`): a free-cost EXP control closes 77 % of the QHN advantage, the rest
      (18.8 millinats/day, CI excludes 0) survives, population-level recovery has no false alarms in any of
      the 7 modules (`results/present_bias_recovery_all.json`; real data favour β-δ in 6 of 7), and
      individual β is recovered at r = 0.70 from effort + submission (0.41 from effort alone). To be confirmed
      on new data.
- [x] Drift (`results/drift.json`, Figure 13): active-day share 0.41 → 0.22 and rush ratio 1.6 → 2.5 from
      the first to the last window of a student — procrastination grows over a course.
- [x] Paper: new subsections (submission rush, stakes, why β is not identified, Exp 4 mechanism, ceiling),
      new Discussion and Limitations, Review 4 in `docs/review_log.md`.

### Session 5 (2026-11-09 evening) — making the joint-model result as solid as OULAD allows (prereg A13–A17)
- [x] A13.1 Individual β recovered in every module from effort + submission (r 0.65–0.83; effort alone 0.16–0.54).
- [x] A13.2 Hyperbolic joint agent (new): decreasing impatience beats exponential (+55 millinats/day with free cost);
      hyperbolic and β-δ are close (QHNc − HYPc = −5): the claim is present bias in the broad sense.
- [x] A13.3 Internal cross-cohort replication: 2013 and 2014 refitted separately, β-δ > free-cost exponential in both
      (+24, +15 millinats/day), 11/13 module-cohorts.
- [x] A13.4 Predictive validity: joint parameters raise failure/withdrawal AUC 0.736 → 0.758; β coefficient negative.
- [x] A13.5 Interim deadlines with joint agents (simulation): no benefit for strongly present-biased agents (prediction
      not supported); consistent with the randomized experiment.
- [x] External test (A14–A15) on the Hyndman & Bisin (2026) randomized deadline experiment (ResearchBox 3063): submission
      rush replicates; pre-registered primary test uninformative (recovery criterion fails for nested models); β-δ predicts
      the effects of imposed deadlines better (missed deadlines, no gain in work); calibrated post hoc test p = 0.093 / 0.053,
      pooled 0.047; 69–75 % of participants choose interim deadlines (commitment demand).
- [x] A16 grid-edge check for β (post hoc): extending β to 0.05 puts 81 % of the mass at β ≤ 0.1 and improves the joint
      fit by 67 millinats/day, but effort prediction by only 0.2: the gain is in the submission decisions.
- [x] A17 (post hoc, decisive): with h = 0, β and the submission precision λ_s enter the hand-in decisions only as a
      product, and λ_s had been fixed at 3,000. Both agents refitted with c and λ_s free (EXPcs, QHNcs): freeing λ_s
      improves EXP by +104 and β-δ by +79 millinats/day; β-δ still wins by +26.1 [25.5, 26.7] (all 7 modules), and by
      +14.0 on effort alone (where the confound does not operate). Claim kept, smaller; the progression is a paper table.
  - [x] A17.2 β recovery with λ_s free: r 0.78–0.86 in all modules (effort alone 0.63–0.82 in this regime).
  - [x] A17.3 No false alarm (0 % of resamples in every module).
  - [x] A17.4 hyperbolic also beats exponential (+13.6); A17.8 equal-parameter form test: β-δ (δ = 1) beats
        exponential by +25.8 and hyperbolic by +12.2 (all modules) — the difference is in hand-in timing.
  - [x] A17.5 replicates in both cohorts refitted separately (+26.9, +25.9; 13/13 module-cohorts).
  - [x] A17.6 predictive validity: AUC 0.736 → 0.771, β coefficient −0.20 [−0.26, −0.14].
  - [x] A17.7 (simulation) interim deadlines lower the reward in 7/7 modules: prediction not supported.
- [x] Memory-lean EB helpers (blocked by units, exact; D-068) after an OOM kill on FFF; demo uses the A17 agents (D-069).
- [x] Paper compiled locally for the first time (TeX Live installed in the VM): 22 pages, no errors.
- [x] Demo uses the joint model (hand-in day input); README "argument in five points"; CogSci paper rewritten; main paper
      restructured around one argument with a new title (D-067).

### Session 6 (2026-11-10) — full audit (new model taking over) and prereg A18
- [x] Code audit of the joint-model pipeline (agents, likelihood counts, EB, split, external-test module): no bug found;
      one more comparison artefact candidate found: the β-δ grid reaches today-costs c/β, f/β and precisions λβ outside
      the exponential grid (23–61 % of the fitted β-δ mass per module lies there). Rule written in
      `docs/improvement_plan.md` §7.
- [x] A18.1 off-grid false alarms: with an exponential truth off the grid, β-δ "wins" by −2.6 to +2.8 millinats/day
      (real: +12.9 to +34.8) — grid effects are an order of magnitude too small.
- [x] A18.2 wide exponential agent (76,800 θ, streamed float32 likelihoods; `make gridcontrol`): QHNcs − EXPw = +24.4
      [23.8, 24.9] millinats/day (effort +12.6), CI above 0 in 7/7 modules; the wide grid gains the exponential agent only
      +1.7. **Claim kept** by the pre-registered rule; +24.4 is now the primary number (paper, README).
- [x] A18.3 the same control on the external randomized experiment (`46/48 … wide`): **mixed**. Main Study +86.0
      [39.2, 135.5], recovery passed, p = 0.003; Supplemental +2.0 [−12.7, 16.9], uninformative (p = 0.130). With the
      original grid the two studies had the opposite roles → the likelihood test is not robust at n ≈ 40 per group; the
      effect predictions (more missed deadlines, no gain in work) still favour β-δ in both studies.
- [x] `make freeprecision`, `make gridcontrol` in `make all`; streamed likelihoods unit-tested; step 56 resumable.
- [x] Search for confirmatory data: three candidates checked, none has deadlines + submission times (plan §7).
- [x] After A18: abstract, introduction, contributions, discussion and conclusion rewritten around the trajectory of the
      estimate (+81.7 → +24.4); external section rewritten for A18.3; CogSci paper, README, review log (items 63–67).
- [x] Clean-clone check (2026-11-11 to 13): fresh clone, `make install data features freeprecision gridcontrol external`,
      then steps 58, 53 and 54 recomputed from scratch (they resume from their results file; `make fresh` now forces
      this). No step failed; every committed result is reproduced byte for byte, except the run-time field
      `seconds` of the four `hb_*` files. `pytest` 62 passed in the clone; `ruff` clean.

### Session 7 (2026-11-14/15) — closing the open items
- [x] Lint clean; appendix layout; clean-clone check of the A17/A18 targets (all results identical); `make fresh`.
- [x] A19 (prereg before any look at timing): rush to submission replicated in an independent dataset (ISILA xAPI logs,
      761 learners, 5 universities; 16.2 events on a submission day vs 2.6 the day before; page views only 5.3 vs 1.5).
      Descriptive: the dataset has no deadlines. `make replication`.
- [x] A20 (prereg before any fit): sophisticated joint agent implemented and unit-tested against a direct recursion;
      distinguishable from the naive agent in 7/7 modules; fits worse (−14.7 [−15.1, −14.4] millinats/day, 7/7 modules) →
      label "naive". Present bias holds under noise-aware planning (+35.6 vs noise-aware exponential). `make sophistication`.
- [x] Paper (new subsection "Naive or sophisticated?", replication paragraph, appendix rows), CogSci, README updated.
- [x] Clean-clone check of `make replication` and `make sophistication` (A19/A20 results deleted first, so recomputed
      from scratch): no step failed, every output identical to the committed files. The external-test files no longer
      carry a wall-clock field, so all committed results are now byte-reproducible.

## Quality gate (§13)
- `pytest`: 62 passed (2026-11-11; incl. paper-macro tests for the main paper and the CogSci paper).
- **Full `make all` from a clean clone (2026-11-02/03): done.** Every committed result was reproduced
  byte for byte (data, trajectories, Exp 1, recovery, fits + ablations + URG, Exp 2–5, validation,
  PPC, population recovery, grid/c robustness, submission-aware robustness, data design, paper
  numbers; NumPyro identical apart from run times). It uncovered four determinism problems, fixed in D-054–D-056 (the last one: the NumPyro check
  was not in `make all` and its subsample depended on resume history; it now runs 3 seeded subsamples). `make all` must run
  sequentially (fit peak ≈ 8 GB, D-053); total ≈ 5–6 h of CPU on the 4-vCPU VM, so run it in
  chunks of targets in the background (each chunk < 2 h).
- Review passes: `docs/review_log.md` (Reviews 1–4).
- Session 4 added `make` targets (mechanism, identification, stakes, submission, ceiling, dday, reliability,
  v3, v3b, presentbias, drift). **Clean-clone check (2026-11-09): every session-4 output reproduced byte for
  byte** (after adopting regenerated `recovery_v3.json`, `fits_v3*.parquet`, `v3*_summary.json` — see review
  item 51 — and making the drift aggregation deterministic, D-062); `paper/numbers.tex` and `README.md`
  identical; 54 tests pass. Never run two fits at once (an overlap caused an OOM kill, D-053).
- Papers: `paper/akrasia_overleaf.zip` and `paper/akrasia_cogsci_overleaf.zip` (built by `make paper`). TeX Live is not
  in the base image; in session 5 it was installed with `apt-get install texlive-latex-base texlive-latex-recommended
  texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra lmodern` to compile and check the PDF.

## Next steps (model improvement, in order)
1. **Confirm the v3b present-bias signal** (exploratory so far, A11–A12; recovery now checked in all 7
   modules): a confirmatory test on data not used to build the model (all OULAD presentations have been
   used, so: another learning-analytics dataset, or a discovery/confirmation split of presentations
   pre-registered before refitting).
2. **Remaining effort–submission tension** (v3b removed 65 %): hidden "done" state; background clicks
   should not count as progress; drift of parameters within a presentation; widen the h and λ_s grids.
3. Re-run Experiment 4 (interim deadlines) with the v3b populations (planning regime: the mechanism map
   predicts a different answer than with the noisy v2 populations).
4. Choices that separate present bias from impatience (commitment, self-set deadlines → Korpus protocol).
5. NumPyro for QHN and all modules (needs a faster likelihood: GPU, a coarser grid, or SVI).
6. Self-experiment: Mohammed logs `data/self/worklog.csv` (copy `worklog_template.csv`).

## Open questions for Mohammed (his decisions)
- Self-experiment: keep the worklog private (default) or publish anonymised numbers?

Resolved: title (delegated, D-050); author = Mohammed Reda Medjadj (D-036); pitch uses the calibrated count (D-035);
no publication of v1 results (D-037).

## December 2026
- 13 December: paper rewritten in plain language, 10 pages, four findings; the 25-page version is at commit 0160610.
- 23 December: claims audit (D-075), public README, licence, citation file, compiled paper in the repository (D-076).
  Later that day: second reading (D-077). The preprint was published on Zenodo on 24 December
  (doi 10.5281/zenodo.25613626). Left to do: a confirmatory test on new data with deadlines and hand-in dates.
