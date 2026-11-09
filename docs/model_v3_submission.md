# Model v3 design: agents that choose when to submit

Status: **design + exploratory simulation only** (2026-11-09). Nothing here has been fitted to real
data. Code: `src/akrasia/stopping.py`, tests `tests/test_stopping.py`, exploration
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

## Next steps

1. Fisher information and parameter recovery of the joint model in the planning regime.
2. Pre-register A9 (hypotheses: joint fit moves λ up and f down; β recovery improves; QHN vs EXP at the
   population level becomes separable in recovery).
3. Fit EXP and QHN jointly to effort and submission (censoring late submissions), compare held-out
   effort log-likelihood with v2 and the predictive ceiling.
