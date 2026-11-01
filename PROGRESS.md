# PROGRESS.md

How to resume in a new session: read `CLAUDE.md`, this file and `DECISIONS.md`; then

```bash
uv sync
make data features exp1 zm_data   # re-downloads raw data (seconds) and rebuilds everything of Day 1
uv run pytest -q
```

and continue at **Next step** below.

## Done — Day 1 (2026-11-01), all items of CLAUDE.md §11 "Day 1"
- [x] CLAUDE.md committed verbatim.
- [x] Literature check → `docs/literature_check.md`. No β-δ / discounting model fitted to OULAD found.
      Closest overlap: Chebolu, Zhang, Ma & Dayan (2026) fit an RL discounting model to the
      Zhang & Ma trajectories (overlaps our validation step, must be cited).
- [x] Repo scaffold, pyproject + uv.lock, Makefile, configs, .gitignore.
- [x] OULAD downloaded and verified (46,750,706 bytes) → `results/data_counts.json`.
- [x] Trajectories (§5) → `data/processed/trajectories.parquet` (149,028 student × window pairs,
      27,769 student-presentations, 125 windows); counts per filter step in
      `results/trajectory_counts.json`.
- [x] Experiment 1 → `figures/fig1_mean_effort_by_tau.pdf`, `figures/fig1b_trajectory_clusters.pdf`,
      `results/exp1_*.{csv,json}`.
- [x] `prereg/hypotheses.md` committed (c32b9e2) before any Zhang & Ma file was downloaded.
- [x] Zhang & Ma data downloaded (`scripts/02_download_zm.py`); n = 84 reproduced exactly
      → `results/zm_sample.json`.

## Next step — Day 2 (Agents)
1. `src/akrasia/agents.py`: EXP, HYP, QHN (naive planner, §6.2) and QHS (§6.3), vectorised over θ.
2. Unit tests (`tests/test_agents.py`): β = 1 QHN == EXP(δ = 1); QHS(β = 1) ≈ QHN(β = 1) as λ → ∞;
   higher c → less effort; higher λ → more deterministic.
3. Policy tables (§6.4) with memory check; then recovery (§6.5) on a small sample first.

## Notes for later steps (found on Day 1)
- **Weekly rhythm.** Figure 1 shows a strong 7-day cycle in effort (deadlines fall on the same
  weekday). The four agents have no day-of-week term: expect misfit; consider a weekday cost term as
  an extension (would apply equally to all four models) — discuss in Limitations at least.
- **Deadline-day dip.** Mean effort peaks the day *before* the deadline (τ = 1) and drops on τ = 0
  in all modules, whereas the §6.2 timing convention makes τ = 0 the peak. Check on Day 2 how this
  affects fits (e.g. submission early on deadline day).
- **Zhang & Ma actions.** 54 % of the 84 students did > 3 units (1.5 h) on at least one day, so
  capping the action at "3+" loses work. Day 4 decision: let cumulative progress E increase by the
  true number of units while the choice likelihood uses the capped category, or widen the action set;
  record in DECISIONS.md.
- Literature to cite: Heidhues & Strack (2021) identification caveat; Loewenstein, Prelec & Seung
  (2026) theory of task division for Experiment 4; Izourane et al. (2026) OULAD clustering for
  Experiment 1. CLAUDE.md §12 lists Zhang & Ma's first author as "Zhang, S."; Crossref says
  Pei Yuan Zhang — fix in refs.bib.

## Open questions for Mohammed
- (none blocking)
