# Model v3 design: agents that choose when to submit

Status (2026-11-09): designed, recovery-tested and **fitted once** (prereg A9; `scripts/32`–`35`,
`results/recovery_v3.json`, `results/v3_summary.json`, `results/v3_grid_control.json`, Figure 11). Code: `src/akrasia/stopping.py`, tests `tests/test_stopping.py`, exploration
`scripts/30_submission_explore.py` → `results/submission_explore.json`.

## Why

Three findings of session 4 point at the same missing piece:

1. **Effort peaks on the submission day, not the deadline day** (`results/deadline_stakes.json`,
   Figure 10): TMAs submitted on time show mean effort 1.59 on the submission day and 0.63 the day
   after; aligned on the deadline, the same pairs drop on the deadline day. The deadline-day dip is a
   composition effect of early submitters.
2. **The fitted v2 populations are in a "noise" regime** (`results/exp4_mechanism.json`): for 40–69 %
   of each module's population mass a noiseless agent would never find working worth its start cost;
   activity is a graded softmax response to small value differences. This is also why β is not
   identified (`results/identification.json`: > 1,000 windows needed at λ ≈ 10, f ≈ 0.27).
3. **Agents drawn from the v2 fitted populations cannot reproduce submission timing**
   (`results/submission_explore.json`): given a submission decision, ~95 % of them submit more than a
   week early in every variant tried (holding cost 0–0.02, submission precision λ, 100 or 1,000, max or
   noise-aware planning), whereas in DDD 84 % of on-time submissions happen in the last 3 days or on
   the deadline day. Agents that do not plan to work have no reason to keep an assignment open.

So effort alone is compatible with a regime (noise-driven activity) that submission timing rules out.
Fitting effort **and** submission jointly should move the fitted population towards agents that plan
their work — exactly the regime where the Cramér–Rao analysis says β becomes identifiable (5–9 windows
at λ = 100, f = 0.03).

## The agent (implemented)

Each day: effort e ∈ {0, …, 3}, then submit or not. Submission ends the task; on the deadline day it
is forced.

- **Grade at a fixed date.** R(E) is valued as received on the deadline day whatever the submission
  day. (A first version paid R at submission: every impatient agent then submitted an empty assignment
  on day one — rejected, DECISIONS D-058.)
- **Holding cost h per open day** (mental load of an unfinished task): the reason to submit as soon as
  one is done.
- **Two-stage choice:** effort softmax with precision λ over V(e) = max_s Q(e, s); submission logistic
  with its own precision λ_s on Q(e, submit) − Q(e, continue). With one softmax over the 8 joint
  actions, submission is a coin flip every day at λ ≈ 10.
- **Planning:** "max" (as v2 naive agents) or "soft" (continuation = expectation under one's own noisy
  future choices without present bias).
- Present bias acts on both sides (O'Donoghue & Rabin, 1999): effort cost is immediate (procrastinate
  effort), holding cost is immediate (submit as soon as possible) — a new source of identifying
  variation for β.

Checks (tests): probabilities sum to one; forced submission at τ = 0; QHN with β = 1 equals EXP; a
precise exponential agent works late and submits on the deadline day; without holding cost agents do
not hand in empty work.

## Preliminary identification result (Cramér–Rao, `results/identification.json`, key `with_submission`)

Same 24 QHN parameter points as the v2 analysis, with h = 0.005 and λ_s = 1,000 fixed. Where the agent
keeps the task open for a while (δ = 0.99, f = 0.03: expected submission 8–25 days into the window),
observing submission lowers the bound for SE(β) ≤ 0.1 at λ = 10 from about 1,400–1,600 windows to
41–119, and leaves it at 5–10 windows at λ = 100. Elsewhere the simulated agents submit almost at once
and the comparison is not meaningful. Exploratory; to be redone with h and λ_s free and fitted values.

## Open design choices (to settle before fitting; pre-register as A9)

1. **Late submissions** (25 % of DDD pairs, 29 % overall): extend the horizon past the deadline with a
   late penalty (extensions are granted at the OU), or censor them at the deadline (likelihood of "not
   submitted by τ = 0" only). Censoring is simpler and loses no on-time information; recommended first.
2. **Free parameters:** δ (or β, δ), f, λ, h, λ_s — two more than v2. Options: fix λ_s large (near-
   deterministic submission given values) or tie λ_s = λ·k with module-level k.
3. **Effort after submission** for the same assessment is not a choice (already handled by A7).
4. **Grid size:** QHN × h × λ_s may need a coarser β-δ grid or a parametric hierarchical model.
5. **Recovery first** (rule 6): Fisher information of the joint model (`fisher_stop` in
   `src/akrasia/identification.py`), parameter and population-level recovery, before any real fit.

## First fit (A9) — results

- **Recovery** (uniform interior prior, 6 windows, DDD; clean-clone re-run with the corrected sampler):
  EXP δ 0.47 (0.48 from effort only), f 0.59, λ 0.72, h 0.24, λ_s 0.62; QHN β 0.07. Under this prior ~86–90 % of simulated windows are submitted more
  than a week early, so the prior mostly covers an unrealistic regime.
- **Regime:** the joint fit moves the populations into the planning regime (share "never worth working"
  from 40–69 % to 0 in 6 of 7 modules; median λ 22–58, f 0.02–0.14; median daily δ 0.90).
- **Timing:** simulated on-time submission timing is much closer to the data (median total-variation
  distance 0.33 vs 0.88 for v2 populations), but agents still submit > 1 week early too often and too
  rarely 1–3 days early (prediction TV < 0.3: not supported).
- **Effort:** held-out effort log-likelihood is 91 millinats/day worse than v2 on the same days; the
  coarser grid explains 9, explaining submission as well costs 81.
- **Degenerate estimates:** fitted holding cost h = 0 in all modules and λ_s at the top of its grid in
  5 of 7: submission is near-deterministic given values, and nothing in the current value function makes
  an open task costly.

Reading: one value function does not explain both daily clicks and the decision to hand in.

## v3b: background activity (A10) — results (`results/v3b_summary.json`, Figure 12)

Days after an early submission look like the first week of a window, so much early activity is not aimed
at the current assessment. v3b mixes a module-level background distribution (estimated on post-submission
days of the fit windows) into the observed effort with per-student weight ω.

- Effort prediction: +59 millinats/day over v3 (65 % of the v3 loss), still −32 vs v2 (EXP; QHN −20),
  of which −9 is the grid.
- ω ≥ 0.5 for most of the population in 6 of 7 modules (median ω 0.5): about half of daily activity is
  background.
- Planning regime kept outside GGG; submission timing slightly worse than v3 (TV 0.43 vs 0.33).
- Recovery (uniform prior): ω r = 0.35, δ 0.35, QHN β 0.06 — population level only.

## Next steps

0. (Done: v3b background activity removes 65 % of the effort loss.)
0b. (Done, exploratory: present bias at the population level under v3b — A11 control EXPc closes 77 % of
    the QHN advantage, QHN remains better by 18.8 millinats/day; population-level recovery in DDD has no
    false alarms; individual β r = 0.70 in the fitted regime. A12 nested check: see
    `results/present_bias_nested.json`.)
1. Diagnose the remaining effort–submission tension: (a) a hidden "done" state (the student considers the work
   finished at a variable effort level, then submits soon after); (b) clicks that are not work on the
   assessment (general study, other modules) — model a baseline activity process separate from
   assessment work; (c) separate time scales (effort precision vs submission precision already
   separate; add a per-window readiness threshold).
2. Extend λ_s beyond 3,000 and allow h > 0.03 (both at grid edges); recover again in the fitted regime.
3. Recovery of β in the fitted (planning) regime, not under a uniform prior.
