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

## Next steps (in order)
1. **Mohammed:** compile `paper/` on Overleaf (upload `paper/` + `figures/`), read it, and answer
   the open questions below.
2. Sensitivity analyses promised in DECISIONS: c ∈ {0.001, 0.01} (D-023); δ = 0.999 for the β-δ
   models (§6.1); κ_m from pre-cutoff windows only in Experiment 3 (review #6); student-cluster
   bootstrap for Figure 1 CIs (D-014).
3. **β-δ with free δ** (4 parameters; compare with 4-parameter versions of EXP/HYP or by BIC):
   the posterior predictive check (Figure 3) shows that δ = 1 forces β-δ agents to jump only on
   the deadline day, while data ramp up over ~5 days. This is the most likely reason H2 failed.
   Re-run recovery first (rule 6) and pre-register the comparison as an amendment.
4. Model the weekly cycle (a day-of-week cost term shared by all four agents) — the posterior
   predictive check shows it is the largest visible misfit. Re-run recovery first (rule 6).
5. Experiment 4: show results by β quintile in the paper (table from `results/exp4_by_profile.csv`);
   compare with Loewenstein, Prelec & Seung (2026).
6. Parametric NumPyro hierarchical model (D-027) and posterior predictive checks per module.
7. Fifth competitor model in the spirit of Jagga & Srivastava (2021) (verify the reference first).
8. Self-experiment: Mohammed logs `data/self/worklog.csv` (copy `worklog_template.csv`) from
   November; run `uv run python scripts/selfexp.py` once ≥ 2 deadlines are logged.
9. Full paper polish, second review pass, then Mohammed sends it for feedback (Wei Ji Ma, Falk
   Lieder) and posts to arXiv.

## Open questions for Mohammed (his decisions)
- Full name and affiliation line for the paper.
- The pitch: keep "27,769 virtual students" (number actually calibrated) instead of "32,593"
  (registrations in OULAD)? The README now uses the calibrated number.
- The headline result is mostly *negative or null* (H2 contradicted, external validation not
  supported, simulated deadlines help only moderately present-biased agents). Publish as is (our
  recommendation: yes, honestly framed), or extend first (weekly-cycle model, step 3)?
- Self-experiment: keep the worklog private (default) or publish anonymised numbers?
- arXiv category: q-bio.NC (primary) or cs.CY / cs.LG?
