# Literature check (Day 1, 2026-11-01)

Goal (CLAUDE.md §11, Day 1): has anyone already fitted present-biased (β-δ / hyperbolic) agents to
OULAD daily activity? Search done via web search, Crossref API, OpenAlex API and arXiv API.
(Semantic Scholar API returned HTTP 429 — rate limited — so it was not used; Google Scholar has no API.)

## Queries run

| Source | Query | Relevant hits |
|---|---|---|
| Web | `OULAD present bias quasi-hyperbolic discounting students` | none on OULAD |
| Web | `"Open University Learning Analytics" procrastination temporal discounting model` | Zhang & Ma 2024; Chebolu et al. (see below) |
| Web | `computational model procrastination fitted to learning management system clickstream hyperbolic discounting` | none fitted to LMS logs |
| Web | `"present bias" OR "quasi-hyperbolic" "learning analytics" OR MOOC OR Moodle log data structural estimation deadlines` | Heidhues & Strack 2021; Bisin & Hyndman |
| OpenAlex | `OULAD procrastination`, `OULAD temporal discounting`, `OULAD present bias`, `OULAD last-minute deadline behavior`, `learning analytics hyperbolic discounting assignment submission` | Izourane et al. 2026 (descriptive only) |
| arXiv | `all:procrastination AND all:discounting` | theory papers only, none on OULAD |
| Crossref | titles of the closest papers (to verify metadata) | see below |

## Verdict

**No paper found that fits β-δ, hyperbolic or any intertemporal-choice agent to OULAD.**
OULAD work on "procrastination" is descriptive / predictive machine learning (clustering, classifiers),
not structural models of discounting. The project's core idea (4 discounting agents × 32,593 students
× daily trajectories + model comparison + simulation of deadlines) appears new.

**But one close overlap must be cited and positioned against:** Chebolu, Zhang, Ma & Dayan (2026)
already fit a reinforcement-learning model with discounting to the **Zhang & Ma (2024) trajectories**
and report that task-inferred discount factors correlate with the lab discount rate. Our "validation"
step (§7) does the same kind of comparison on the same data. → Our validation is therefore not a new
finding in itself; it is a check that *our* model family, calibrated the same way as on OULAD, recovers
a meaningful individual difference. The paper must cite them and say so.

## Closest works (verified metadata)

1. **Chebolu, S., Zhang, P., Ma, W. J., & Dayan, P. (2026).** Now or later: A reinforcement learning
   model of behavioural delay. PsyArXiv preprint. https://doi.org/10.31234/osf.io/a6nz8_v1
   — Fits an RL model (discounting + effort + efficacy) to the Zhang & Ma semester trajectories;
   inferred discount factors correlate with impulsivity, procrastination self-reports and the
   monetary discounting task. **Overlaps our Zhang & Ma validation.**
2. **Chebolu, S., & Dayan, P. (2024).** Optimal and sub-optimal temporal decisions can explain
   procrastination in a real-world task. PsyArXiv preprint (CogSci 2024 paper).
   https://doi.org/10.31234/osf.io/69zhd — Taxonomy of procrastination; simulates exponential vs
   inconsistent discounting vs "waiting for interesting tasks"; preliminary comparison with real data.
3. **Izourane, F., Bella, B., Ardchir, S., Ounacer, S., & Azzouazi, M. (2026).** Decoding online
   student behavior and procrastination using clustering and predictive analytics. *International
   Journal of Online and Biomedical Engineering (iJOE)*, 22(7).
   https://doi.org/10.3991/ijoe.v22i07.61225 — k-means (6 profiles) on OULAD submission-timing and
   engagement indicators + supervised classifiers. **Overlaps our Figure 1b (clustering) only; no
   discounting model.** Cite it in Experiment 1.
4. **Heidhues, P., & Strack, P. (2021).** Identifying present bias from the timing of choices.
   *American Economic Review*, 111(8), 2594–2622. https://doi.org/10.1257/aer.20191258
   — Shows that completion timing alone does not identify present bias without parametric
   assumptions on the payoff distribution. **Important caveat for our identification argument**:
   our identification rests on the parametric choice (convex cost c·e², saturating reward, softmax).
   Recovery tests (§6.5) only show identifiability *within* our model, not against this critique.
5. **Loewenstein, Y., Prelec, D., & Seung, H. S. (2026).** Stochastic procrastination and optimal
   task division. openRxiv preprint. https://doi.org/10.64898/2026.09.05.749376 — Theory: with
   hyperbolic discounting, dividing a task (and enforced breaks) reduces delay; optimal division
   equalizes completion probabilities across subtasks. **Directly relevant to Experiment 4** (interim
   deadlines) — a theoretical prediction our simulator can be compared with.
6. Bisin & Hyndman (2019) — already in CLAUDE.md §12 (closest structural field work).
7. Zhang, J. et al. (2023). E-learning behavior categories and influencing factors of STEM courses:
   a case study of OULAD. *Sustainability*, 15(10), 8235. https://doi.org/10.3390/su15108235
   — ML / factor analysis on OULAD behaviour; no discounting. Background only.

## Correction to CLAUDE.md §12

Crossref (DOI 10.1038/s41598-024-65110-4) lists the Zhang & Ma authors as **Pei Yuan Zhang** and
Wei Ji Ma, *Scientific Reports* **14**, article **14642** (2024). CLAUDE.md §12 writes "Zhang, S." —
use "Zhang, P. Y." in `paper/refs.bib`.

## Candidates to add to CLAUDE.md §12

Items 1–5 above were checked on 2026-11-01 (Crossref / OpenAlex metadata). They are listed here; they
will be copied into §12 when the paper first cites them (see DECISIONS.md D-012).
