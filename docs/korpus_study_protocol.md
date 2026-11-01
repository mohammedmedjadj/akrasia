# Korpus study protocol (design only — NOT implemented)

Status: draft design for discussion (CLAUDE.md §8.3). **No data collection on real users is
implemented in this repository, and none may start before the approvals listed in §7.**

## 1. Question

Do personalised interim milestones, scheduled from a student's estimated procrastination profile,
increase on-time completion of a long task compared with no milestones? This is the human test
that the Akrasia simulations (Experiment 4) cannot provide: simulations only say what calibrated
*virtual* students would do.

## 2. Design

- Two-arm randomised controlled trial, individual randomisation 1:1, stratified by school level
  and by baseline profile (late-rush vs steady in a baseline task).
- **Control:** the usual Korpus experience (one final deadline).
- **Intervention:** 1–3 interim milestones in the same task, placed according to the simulated
  optimal schedule for the student's profile (`results/optimal_schedules.csv`), with a reminder
  on each milestone day. Same total task, same final deadline, no extra grade weight.
- Duration: one task of 3–5 weeks. Baseline: one earlier task, used only to estimate the profile.

## 3. Participants

Korpus users who are minors (secondary school). Inclusion: user and parent/guardian have both
given informed consent; the student is working on an eligible long task. Exclusion: withdrawal of
consent at any time; no special treatment of any student based on the results.

## 4. Outcomes (to be pre-registered before launch)

- Primary: task completed by the final deadline (yes/no).
- Secondary: share of work done in the last 3 days; number of active days; self-reported stress
  (short validated scale, optional item).
- Analysis: intention-to-treat difference in completion rate with 95 % CI; heterogeneity by
  baseline profile (pre-specified). Sample size from a power calculation on the expected effect,
  documented before launch.

## 5. Data and privacy

- Data minimisation: only daily activity counts, milestone days, completion and the optional
  stress item. No free text, no grades beyond completion.
- Pseudonymised identifiers; the key linking identifiers to people is held separately by the
  responsible adult, not by the analyst. Data stored in the EU, deleted after the study period.
- Compliance with the GDPR rules for minors (parental consent below the age of digital consent in
  France, 15 years).

## 6. Rights of participants

- Opt-out at any time without consequence, from inside the app, with deletion of the data.
- The intervention never penalises a student (milestones carry no grade).
- Plain-language information sheet for students and parents.

## 7. Oversight and approvals (required before launch)

- Review of this protocol by a responsible adult (teacher or researcher) who is independent of
  the developer, and, where applicable, by an ethics committee / the school's data protection
  officer.
- Written sign-off recorded in this file before any data collection is implemented.

## 8. Not in this repository

The repository contains no code that collects data from Korpus users. Any implementation would be
a separate, reviewed change after the approvals above.
