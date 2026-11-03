# PROGRESS.md

How to resume in a new session: read `CLAUDE.md`, this file and `DECISIONS.md`; then

```bash
uv sync --extra jax --extra app --extra bayes
make data features exp1 zm_data      # re-downloads raw data (seconds) and rebuilds Day-1 outputs
make fit                             # ≈ 30 min (model v2), needed by everything downstream (data/cache/)
uv run pytest -q
```

Key numbers: README "Key results" (generated) and `results/`. The paper (`paper/main.tex`) is a
**working draft, not for publication** (Mohammed's decision D-037).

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

## Quality gate (§13)
- `pytest`: 44 passed (incl. paper-macro tests for the main paper and the CogSci paper).
- **Full `make all` from a clean clone (2026-11-02/03): done.** Every committed result was reproduced
  byte for byte (data, trajectories, Exp 1, recovery, fits + ablations + URG, Exp 2–5, validation,
  PPC, population recovery, grid/c robustness, submission-aware robustness, data design, paper
  numbers; NumPyro identical apart from run times). It uncovered four determinism problems, fixed in D-054–D-056 (the last one: the NumPyro check
  was not in `make all` and its subsample depended on resume history; it now runs 3 seeded subsamples). `make all` must run
  sequentially (fit peak ≈ 8 GB, D-053); total ≈ 5–6 h of CPU on the 4-vCPU VM, so run it in
  chunks of targets in the background (each chunk < 2 h).
- Review passes: `docs/review_log.md` (Reviews 1–3).
- Papers not compiled in the VM (no LaTeX) — `paper/akrasia_overleaf.zip` and
  `paper/akrasia_cogsci_overleaf.zip` (built by `make paper`).

## Next steps (model improvement, in order)
1. **Identifiability is the bottleneck** — the data-design study shows that more windows of the same
   kind do not identify individual β. What could: (a) choices that separate present bias from
   impatience (commitment options, self-set deadlines → Korpus protocol); (b) submission time as an
   observed stopping choice (a structural model of "finish now vs later"); (c) a finer effort scale
   (needs a larger action set in the agents). Re-run recovery before any fit (rule 6), pre-register.
2. Deadline-day dip and late submissions (29 % of submissions are late): model the deadline as soft.
3. Test the β-δ vs exponential distinction where it should be identifiable: designs with
   commitment choices or varying deadline spacing (Korpus study protocol, `docs/korpus_study_protocol.md`).
4. NumPyro for QHN and all modules (needs a faster likelihood: GPU, a coarser grid, or SVI).
5. Self-experiment: Mohammed logs `data/self/worklog.csv` (copy `worklog_template.csv`).

## Open questions for Mohammed (his decisions)
- Self-experiment: keep the worklog private (default) or publish anonymised numbers?
- arXiv category (later): q-bio.NC (primary) or cs.CY / cs.LG?

Resolved: title (delegated, D-050); author = Mohammed Reda Medjadj (D-036); pitch uses the calibrated count (D-035);
no publication of v1 results (D-037).
