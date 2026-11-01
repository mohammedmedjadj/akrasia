# Review log (CLAUDE.md §13)

## Review 1 — 2026-11-01, first complete version (skeptical-reviewer pass)

Read as a reviewer: overclaiming? missing limitation? leakage in Experiment 3? simulation presented
as evidence? Findings and what was done.

| # | Issue | Severity | Action |
|---|---|---|---|
| 1 | **Forking paths.** The cost function (fixed start cost f, c fixed) and the grid ranges were changed after diagnostic fits on real data, and HV1–3 were run once on an intermediate grid. | High | All changes are in dated prereg amendments A2–A3 (with the intermediate HV results disclosed) and DECISIONS D-022–D-024; the paper's Limitations section says so. The model change was justified by a baseline comparison, not by hypothesis outcomes. |
| 2 | **Identifiability.** Discount parameters are recoverable only inside a low-noise region, and only ≈ 6–8 % of real fits fall in it. | High | Stated in abstract, results and discussion; per-student β/δ/k are not interpreted outside the region; HV tests restricted to the region as pre-registered (A1). |
| 3 | **Weak model recovery** (≈ 29–32 % correct, chance 25 %), so per-student "best model" shares (H2) are noisy labels. | High | Confusion matrix in Figure (recovery) and text; population log-likelihood reported next to shares. H2 reported as contradicted, not as evidence for EXP. |
| 4 | **Agents do not beat a trivial baseline on average** (per-student constant multinomial). | High | Reported in Experiment 2 and README. The claim is limited to "the agents capture the deadline dynamics", not "the agents are the best description of behaviour". |
| 5 | **HV3 circularity.** Fitted k and MUCD both come from the same Zhang & Ma trajectories. | Medium | Text calls HV3 a consistency check; the external tests (HV1, HV2 vs lab ln k) are the validation, and they are not supported. |
| 6 | **Experiment 3 leakage check.** Parameters fitted only on windows with deadline < day 100; only students registered at day 100; raw features from the same windows; GroupKFold by presentation. κ_m (module median window effort) is computed from all windows of the module, i.e. it uses post-cutoff activity of other students — a module-level constant, no label information. Model choice (HYP) uses Experiment 2 on all data. | Low | Documented here and in DECISIONS D-025. Could be tightened by computing κ_m from pre-cutoff windows only (backlog). |
| 7 | **Simulation presented as evidence?** | High risk | Experiment 4 text, figure caption, README and abstract all say "simulation, not evidence about people". H4b "supported" is phrased as a property of simulated EXP agents. |
| 8 | **Pitch number.** The CLAUDE.md pitch says "32,593 virtual students", but 32,593 is the number of registrations; 27,769 student-presentations were actually calibrated. | Medium | README pitch changed to the calibrated number; flagged to Mohammed (his wording to decide). |
| 9 | **Ariely & Wertenbroch (2002)** is listed as retracted by Crossref. | Medium | Cited only as an open/contested claim, with the replication and Data Colada; retraction noted in refs.bib and CLAUDE.md §12. |
| 10 | **Weekly cycle and deadline-day dip** are not modelled. | Medium | Posterior predictive check figure shows it; Limitations section. |
| 11 | Figure 1 CIs ignore within-student correlation. | Low | DECISIONS D-014; to replace by a student-cluster bootstrap. |
| 12 | Paper not compiled in the VM (no LaTeX). | Low | Compile on Overleaf; check every macro resolves (no "??"). |
| 13 | **H2 failure may be a specification artefact.** The posterior predictive check shows β-δ agents with δ = 1 can only jump on the deadline day, while students ramp up over ~5 days (EXP/HYP can). | High | Stated in Discussion and Figure 3 caption: the result concerns the δ = 1 specification, not present bias in general. β-δ with free δ is next step #3 in PROGRESS.md. |
| 14 | **Hierarchical vs baseline fairness.** The agents beat the per-student baseline only after pooling; the baseline was given the same pooling (module-level Dirichlet prior) before comparing. | Medium | Both pooled numbers reported (Hierarchical model section). |
| 15 | **Mechanical correlation in the observational check** (raw last-3-days share vs window length, ρ = −0.91). | Medium | Replaced by the rush ratio (share / uniform share), which shows no relation (DECISIONS D-033). |
| 16 | **Non-deterministic simulation order** (Polars group order) broke seeded reproducibility of Experiment 4. | Medium | Fixed (D-034) and Experiment 4 re-run. |
