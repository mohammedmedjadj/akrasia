# PROGRESS.md

How to resume in a new session: read `CLAUDE.md`, this file and `DECISIONS.md`; then

```bash
uv sync --extra jax --extra app
make data features exp1 zm_data      # re-downloads raw data (seconds) and rebuilds Day-1 outputs
make fit                             # ≈ 5 min, needed by everything after Experiment 2 (cache in data/cache/)
uv run pytest -q
```

and continue at **Next steps** below. Key numbers: README "Key results" (generated) and `results/`.

## Done (2026-11-01) — first complete version (§11 Days 1–5 and most of November → December)

Day 1 — Data
- [x] CLAUDE.md committed verbatim; §12 later updated with verified references (as §1.2 requires).
- [x] Literature check (`docs/literature_check.md`): nobody fitted discounting agents to OULAD;
      closest overlap = Chebolu, Zhang, Ma & Dayan (2026) on the Zhang & Ma data.
- [x] Scaffold, OULAD download + counts, trajectories, Experiment 1, prereg, Zhang & Ma n = 84
      reproduced exactly (r = 0.282).

Day 2 — Agents
- [x] Four agents + unit tests; policy tables; parameter and model recovery.
- [x] **Model change** (DECISIONS D-022–D-024, prereg A2–A3): fixed start cost f added, c fixed,
      grid widened. Recovery passes for all four discount parameters only inside the identifiable
      region (fitted λ ≥ 100, 0.003 ≤ f ≤ 0.3); model recovery weak (≈ 30 %).

Day 3 — Fitting
- [x] All 27,769 student-presentations fitted (4 models, grid MLE) → `results/fits.parquet`.
- [x] Experiment 2 + Figure 2: **H2 contradicted** (EXP most frequent winner, QHN ≈ 20 %); agents
      do not beat a per-student constant baseline on average.

Day 4 — Prediction and validation
- [x] Experiment 3: 3 HYP parameters AUC 0.74 vs LightGBM 0.82 (≈ 90 % of the AUC).
- [x] Zhang & Ma validation: HV1, HV2 not supported; HV3b supported (partly circular); HV3a not.
- [x] Experiment 4 (S0–S2, S3 for QHS, optimal schedules, observational check).

Day 5 — Publish
- [x] README with generated key results; Streamlit demo (`app/streamlit_app.py`, logic in
      `src/akrasia/demo.py`, tested); paper draft `paper/main.tex` (all sections, numbers from
      `paper/numbers.tex`).

November → December (done early)
- [x] Experiment 4 complete + `results/optimal_schedules.csv`.
- [x] Experiment 5 (JAX learned discount): the learned curve beats all four parametric agents on
      held-out data in 4 of 7 modules; it keeps the next 2–3 days almost undiscounted, then drops.
- [x] Hierarchical model (empirical Bayes on the grid) + posterior predictive check (Figure 3):
      with pooling, all four agents beat an equally pooled constant baseline in 6 of 7 modules
      (EXP best). The PPC shows why β-δ (δ = 1) loses: it can only jump on the deadline day.
- [x] Korpus protocol (design only), teacher dashboard prototype, self-experiment script.
- [x] Internal review pass (`docs/review_log.md`).

## Quality gate (§13) status
- `pytest`: 35 passed. Paper macros: all 149 defined from `results/` (test_paper_macros).
- Every step was run individually in this session; `make all` was not re-run end-to-end from a
  clean clone in one go (≈ 1.5 h of CPU, dominated by Experiment 5 ≈ 55 min and the hierarchical
  model ≈ 18 min). Do it once at the start of a future session (`make all`, background, resumable).
- Figures checked visually (Figures 1, 1b, 2, 3, 4, 5, recovery, demo screenshot).
- Review pass logged in `docs/review_log.md` (14 items).
- Paper not compiled here (no LaTeX in the VM) — compile on Overleaf.

## Not yet done relative to CLAUDE.md (honest audit, 2026-11-01)
- §13 quality gate: `make all` not yet re-run end-to-end from a clean clone.
- §6.1: δ = 0.999 robustness check of the β-δ models — not run.
- §6.4 step 4: optional L-BFGS local refinement after the grid MLE — not implemented.
- §10 / §11 "Hierarchical model": done as empirical Bayes on the grid, not NumPyro (D-027).
- §7 Experiment 5: per-student f and λ with c fixed (D-022/D-023), not per-student c.
- §9: paper not compiled in the VM; draft ≈ 8–9 pages, no appendix yet.
- §10 extensions: effort-cost heterogeneity by resource type, the fifth (Jagga & Srivastava)
  competitor and the CogSci short paper — not started.
- Small items: student-cluster bootstrap for Figure 1 CIs (D-014); κ_m from pre-cutoff windows in
  Experiment 3 (review #6); c ∈ {0.001, 0.01} sensitivity (D-023).

## Publication gate (Mohammed, D-037)
The first-version results are **not** to be published. Improve the model first; re-run the whole
pipeline (recovery → fits → Experiments 2–5 → validation) on the improved model, with every
change pre-registered as a dated amendment *before* fitting real data.

## Model improvement plan (next sessions, in order)
1. **β-δ with free daily δ** (QHN/QHS get δ; give EXP/HYP a matching 4th parameter or compare by
   BIC and held-out LL): Figure 3 shows δ = 1 forces β-δ agents to jump only on the deadline day
   while students ramp up over ~5 days — the most likely reason H2 failed. Covers the δ = 0.999
   check. Recovery first (rule 6), amendment A4 first.
2. **Weekly cycle**: a day-of-week effort-cost term shared by all agents (largest visible misfit in
   Figure 3), and the deadline-day dip (submission early on the deadline day).
3. **Hierarchical fitting as the primary fit** (empirical Bayes now; NumPyro parametric version)
   — per-student MLE over-fits; with pooling the agents beat a pooled baseline.
4. **Identifiability**: more informative effort scale (e.g. 5 levels or clicks counts), so that more
   than ~8 % of students fall in the identifiable region.
5. Fifth competitor (uncertainty about task difficulty, Jagga & Srivastava 2021 — verify reference).
6. Then: re-run Experiments 2–5 and the Zhang & Ma validation, sensitivity analyses, full paper,
   second review pass, and only then Mohammed decides about feedback/arXiv.

Other: Mohammed logs `data/self/worklog.csv` (copy `worklog_template.csv`); run
`uv run python scripts/selfexp.py` once ≥ 2 deadlines are logged.

## Open questions for Mohammed (his decisions)
- Self-experiment: keep the worklog private (default) or publish anonymised numbers?
- arXiv category (later): q-bio.NC (primary) or cs.CY / cs.LG?

Resolved 2026-11-01: author = Mohammed Reda Medjadj (D-036); pitch uses the calibrated count
(D-035); no publication before the model is improved (D-037).
