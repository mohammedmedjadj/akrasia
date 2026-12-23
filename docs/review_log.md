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

## Review 2 — 2026-11-01, model v2 (skeptical-reviewer pass)

| # | Issue | Severity | Action |
|---|---|---|---|
| 17 | **Garden of forking paths, round 2.** v2 (free δ, weekday bias, EB) was designed after seeing v1 results; confirmatory tests use the same data. | High | Stated in prereg A4, in the paper's Limitations and introduction; v1 reported in Appendix A. |
| 18 | **Claims about present bias.** With free δ the population median β is 1 in most modules, but recovery shows the share of β < 1 is over-estimated and QHN vs EXP is not separable in BBB. | High | Paper reports shares as upper bounds and states that the data do not identify individual present bias; H5 called uninformative. |
| 19 | **Zhang & Ma validation.** Recovery in that environment fails (r ≤ 0.35). | High | HV1–HV3 reported as uninterpretable (pre-registered rule A4/A5); no conclusion drawn. |
| 20 | **Simulated interim deadlines lower completion for present-biased agents.** Could be read as "deadlines hurt". | High | Text: property of simulated agents with a start cost; not evidence about people; inherits identification limits. |
| 21 | **Grid resolution vs effect sizes.** Grid refinement gains (EXP median 3 millinats/day) are of the same order as H5/H6 differences. | Medium | Caveat in the Estimation paragraph; H7 and URG differences are larger. |
| 22 | **URG comparison fairness.** URG has 3 parameters like EXP/HYP; recovery shows URG vs EXP is distinguishable. | Low | Reported with recovery evidence. |
| 23 | **Experiment 3 EB features.** The population distribution is estimated on all eligible students (unsupervised, no labels), i.e. transductive. | Low | Documented in `predict.fit_pre_cutoff`; MLE features (no pooling) give a similar AUC (reported). |
| 24 | Review 1 item 6 (κ_m leakage in Experiment 3) was a false alarm: κ_m is computed from pre-cutoff windows. | — | Corrected here. |

## Review 3 — 2026-11-02 (session 3 additions)

| # | Issue | Severity | Action |
|---|---|---|---|
| 25 | **Robustness text written before results** (A7 paragraph). | Medium | Wording checked against `results/subtrunc_summary.json` and corrected ("dip shrinks but remains"). |
| 26 | **Data-design curves are single simulated populations** and non-monotonic. | Medium | Stated in the paper; replicates are a backlog item. |
| 27 | **False alarms in the data-design study** (EXP-generated populations attributed to QHN at 3 and 12 windows) may come from the coarser δ grid of QHN. | Medium | Stated as a caveat; a matched-grid rerun is a backlog item. |
| 28 | **Title** now states the identifiability contribution; no overclaim of present bias. | — | D-050. |
| 29 | **Full `make all` from a clean clone (2026-11-02/03)** reproduced all committed outputs byte for byte (fits, ablations, Exp 2–5, validation, recovery, robustness), after fixing three determinism bugs it uncovered: Exp 3 feature-column order (AUC 4th decimal), PPC key order, data-design seeding under resume (D-054, D-055). Parallel targets caused an OOM kill; `make all` is sequential (D-053). | Medium | Fixed and documented. |
| 30 | Review 3 items 26 (single populations) and 27 (false alarms) partly addressed: 3 replicates per design; false alarms are frequent below ≈ 24 windows and are reported in the paper. | — | Matched-grid rerun still in backlog. |
| 31 | **NumPyro check not reproducible from a clean clone**: not part of `make all` (paper macros undefined, test failed), and its student subsample depended on resume history. | Medium | Added to `make all`; per-(module, model, subsample) seeds; 3 independent subsamples. The estimates move with the subsample by about as much as one fit's 95 % interval, and in GGG the EB value lies below the subsample range: the paper now says so (D-056). |

## Review 4 — 2026-11-09 (session 4: audit and deepening)

| # | Issue | Severity | Action |
|---|---|---|---|
| 32 | **Experiment 4 contradicted theory** (interim deadlines lowered completion of present-biased agents). Bug? | High | Not a bug: a β × λ sweep shows the commitment benefit for precise agents and a split penalty for noisy/high-start-cost agents (concave reward split into separately saturating parts). The fitted agents are noisy, hence the negative average. Paper now explains it (Figure 7) and a unit test checks the commitment effect. |
| 33 | **Deadline-day dip explained by a noon cut-off?** (current OU rule) | Medium | Not supported: students who submit on the deadline day work *more* that day than the day before; the dip comes from early submitters. Reported; the 2013–14 cut-off rule is not verified and is not used as an argument. |
| 34 | **Submission-aligned peak may be mechanical** (CMA submission is a quiz, whose clicks count as effort). | Medium | Alignment restricted to TMAs (99 % of pairs); caveat that aligning on a chosen event conditions on it. |
| 35 | **Stakes analysis confounded by window length** (heavier assessments have longer windows). | Medium | Partial correlations controlling H reported; raw correlations would have suggested an effect. |
| 36 | **Reliability is not validity.** Split-half correlations of EB posterior means can be high even when estimates track the truth poorly (both halves shrink in the same way). | High | The model-implied analysis also reports the correlation of each half with the true simulated parameter; the paper reports both. |
| 37 | **Predictive ceiling fairness.** The ceiling uses the window length H, which the agents do not use, and LightGBM may exploit module identity. | Low | Stated in the text; the agents' EB also pools within module. |
| 38 | **Typed numbers in generated texts.** The README script contained a typed "5–9 windows" and "median 6". | Medium | Replaced by values computed from `results/identification.json` and the trajectories (rule §1.1). |
| 39 | **Stale caveat** ("one simulated population per design") in both papers after replicates were added (D-055). | Low | Fixed. |
| 40 | **Model v3 (submission) is a design, not a result.** Risk of presenting the preliminary Cramér–Rao comparison as a finding. | Medium | Labelled preliminary in the paper and the design document; no real-data fit; pre-registration A9 before any fit. |
| 41 | **Unfair v3–v2 comparison?** v3 uses a coarser grid and a different likelihood. | High | Effort-only predictive log-likelihood on identical days (asserted); v2 refitted on v3's grid isolates the grid effect (−9 of −91 millinats/day). |
| 42 | **v3 estimates at grid edges** (h = 0 everywhere, λ_s at its maximum in 5 of 7 modules). | Medium | Reported in the paper; widening the grids is the first v3 next step. Individual v3 parameters not interpreted (β recovery 0.07). |
| 43 | **Abstract claims** ("hundreds of assessments", "help only precise, present-biased agents") must follow from generated numbers. | Medium | Checked against `results/identification.json` (271–1,020 at the fitted regime) and `results/exp4_mechanism.json`. |
| 44 | **v3b background distribution estimated from post-submission days** — selected students (early submitters) and possibly lower activity after relief. | Medium | Estimated on fit windows only; stated as an approximation (D-060); ω read at the population level (recovery 0.35). |
| 45 | **Drift confounded with assessment identity** (later windows are different assessments). | Medium | Rush ratio adjusts for window length; confound stated in the paper. |
| 46 | **Derived phrases** ("two thirds") replaced by generated values (`\vbShareResolved`). | Low | Done. |
| 47 | **Too-good-to-be-true v3b QHN advantage (+82 millinats/day).** | High | Diagnosed as mostly a cost-scale artefact (c fixed); EXPc control closes 77 %; decision rule pre-set (A11); population-level recovery in the fitted regime; nested QHNc robustness (A12). Reported as exploratory, conditional on a misspecified model, one module checked. |
| 48 | **Forking paths in session 4** (v3 → v3b → controls, all motivated by the data). | High | Every step pre-registered before its fit (A9–A12) with predictions, including failed ones; the paper calls the present-bias result a hypothesis for a confirmatory test on new data. |
| 49 | **Recovery of the present-bias comparison checked in one module only.** | Medium | Extended to all 7 modules (`results/present_bias_recovery_all.json`): 0 % false alarms, 100 % detection; real-data advantage in 6 of 7 modules (GGG negative). |
| 50 | **No untouched hold-out remains in OULAD** for a confirmatory test (every presentation informed modelling choices). | High | Stated in PROGRESS/plan; confirmatory test must use new data or a pre-registered split refit from scratch. |
| 51 | **Clean-clone re-run found `results/recovery_v3.json` produced by two code versions** (EXP part before the sampler fix for short axes). | Medium | Replaced by the clean-clone output; paper wording made direction-neutral (δ recovery 0.48 → 0.47: no gain from submission under a uniform prior); dated note under A9. `fits_v3.parquet` and `v3_summary.json` also replaced by the clean-clone versions (extra columns/keys only; same numbers). |
| 52 | **Clean-clone check of all session-4 targets.** | — | All outputs byte-identical (paper numbers, README, figures' sources), after the fixes of items 51 and D-062; `present_bias_recovery_all.json` replaced by the fresh-run file (same content, key order of a resumed run differed). |

## Review 5 — 2026-11-09 (session 5: severe tests of the joint-model signal)

| # | Issue | Severity | Action |
|---|---|---|---|
| 53 | **The present-bias advantage was partly an artefact of a fixed auxiliary parameter.** Item 42 noted λ_s at its grid maximum; A16 (β extended downwards) improved the joint fit by 67 millinats/day with no change in effort prediction. Algebra: with h = 0 the submission log-odds are λ_s·β·(δ^τ R − δ G), so β acted as a free submission precision that the exponential agent (λ_s fixed at 3,000) lacked. | High | A17 pre-registered with a decision rule before fitting: both agents with c and λ_s free. The advantage falls from +50.3 to +26.1 millinats/day (CI [25.5, 26.7]) and grows on effort alone (+8.7 → +14.0). All earlier comparisons are kept in a generated table (`paper/table_controls.tex`) so the reader sees how each control moved the estimate. Recovery (A17.2), false alarms (A17.3), form (A17.4), cohorts (A17.5), validity (A17.6) and simulation (A17.7) re-run with the new agents. |
| 54 | **Individual β recovery (A13.1) used the true λ_s.** | High | A17.2: with λ_s free, β r = 0.78–0.86 in all modules, λ_s r = 0.81–0.88. Effort alone also recovers β in that regime (0.63–0.82): the paper now says identifiability comes mostly from the regime the joint model reveals, only partly from the extra observations. |
| 55 | **OOM kill on the largest module** with 24,000-θ grids (14 GB). | Medium | EB helpers blocked by units (exact), tables freed early (D-068); interrupted modules resumed from cache. |
| 56 | **Paper never compiled in the VM.** | Medium | TeX Live installed; first local compile found a Unicode minus (error), a table 78 pt too wide, a non-rendering \mathbb{1}, bitmap fonts and caption quotes lost to shell expansion; all fixed. |

## Review 6 — 2026-11-10 (session 6: full audit of the joint-model pipeline)

| # | Issue | Severity | Action |
|---|---|---|---|
| 57 | **Implicit freedoms of the β-δ agent in the effort choice.** λ(−C + βM) = λβ(−C/β + M): the β-δ grid reaches today-costs (c/β ≤ 0.2, f/β ≤ 4) and precisions (λβ ≥ 0.15) outside the exponential grid (c ≤ 0.03, f ≤ 1, λ ≥ 3); 23–61 % of the fitted β-δ mass per module lies there. On-grid recovery studies cannot detect this. | High | A18 pre-registered before running, with a decision rule: off-grid false-alarm simulation (A18.1: false advantage −2.6 to +2.8 vs real +12.9 to +34.8 millinats/day) and a wide exponential agent on a superset grid of 76,800 θ (A18.2), whose comparison replaces the earlier one as the primary number. |
| 58 | **Same range problem in the external test** (HB grids: c/β ≤ 1.5 vs c ≤ 0.3; f/β ≤ 50 vs f ≤ 10; λβ ≥ 0.02 vs λ ≥ 0.1), and A15's bootstrap null is on-grid. | High | A18.3: both studies and the bootstrap re-run with a wide exponential grid; its numbers become the primary external result. |
| 59 | **β-δ had one parameter more than the hyperbolic agent** in the form comparison (A17.4). | Medium | A17.8: β-δ with δ = 1 (six parameters); still +12.2 over hyperbolic, located in hand-in timing (effort only +1.5). |
| 60 | **Grid too large for memory** (A18.2). | Medium | Likelihoods streamed by chunks of θ in float32 (`stopfit.loglik_stream`), unit-tested against the table path. |
| 61 | **Long steps lost on container restarts** (three restarts in sessions 5–6). | Medium | Steps 53, 54, 56, 58 and all fits resume per module; queued chains are restartable. |
| 62 | **No confirmatory dataset.** Three open datasets checked; none has deadlines and submission times with daily activity. | High | Stated in the paper's limitations; present-bias claims remain exploratory. |
| 63 | **A18.2 outcome.** QHNcs − EXPw = +24.4 [23.8, 24.9] millinats/day, 7/7 modules; the wide grid gains the exponential agent +1.7. | — | Claim kept by the pre-registered rule; +24.4 is the number reported in abstract, Table of controls, README. |
| 64 | **A18.3 outcome: the external likelihood test is not robust.** Wide grid: Main +86.0 (recovery passed, p = 0.003), Supplemental +2.0 (uninformative). Original grid: Main +23.5 (p = 0.093), Supplemental +82.3 (p = 0.053). The two studies exchange roles. | High | Paper section rewritten ("supported in one study, uninformative in the other" + "Sensitivity to the exponential grid"); abstract, discussion, limitations, short paper and README say the test is sensitive to the comparison model; both sets of numbers reported. |
| 65 | **Overclaims in the rewrite draft.** "shrank under each control" (false: A12 raised the estimate), "absent off the grid" (false: +2.8 in DDD), a hand-typed "threefold". | Medium | Reworded before installation; no number typed by hand. |
| 66 | **Appendix table overflowed the page** (160 pt) after the A18 rows. | Low | Split in two tables. |
| 67 | **Clean-clone check of `freeprecision`, `gridcontrol` and the wide external runs.** | Medium | Done 2026-11-13 in a fresh clone: all outputs identical to the committed files (only the `seconds` field of the `hb_*` files differs). Found on the way: steps 53, 54 and 58 resume from their committed results file, so a plain `make` did not recompute them; they were re-run from scratch (identical) and `make fresh` was added. |
| 68 | **16 lint warnings** (closures in loops used within the iteration, style). | Low | Fixed or annotated without changing behaviour; `ruff` clean, 62 tests pass. |
| 69 | **Second search for confirmatory data** (ISILA xAPI dataset, ACcoding). | High | Neither has assessment deadlines with daily activity; recorded in `docs/improvement_plan.md` §7. Still open. |

## Review 7 — 2026-11-15 (closing pass)

| # | Issue | Severity | Action |
|---|---|---|---|
| 70 | **The descriptive claim rested on OULAD and one small experiment.** | Medium | A19: pre-registered replication on an untouched dataset (ISILA); supported; the conservative page-views-only figure is given next to the main one, and the text says the peak partly reflects work done in one sitting. |
| 71 | **The paper named a sophisticated joint agent as future work while the original plan (§6.3) required one.** | Medium | A20: implemented, unit-tested against an independent recursion, discriminability checked first, then compared; naive fits better. Discussion updated: the commitment demand in the experiment and naivety in OULAD point to partial sophistication, which is not modelled. |
| 72 | **`soft` plan read the background-mixed policy on the deadline day.** | Low | Fixed (D-072); no committed result affected. |
| 73 | **Full read of the compiled paper.** | — | No inconsistency found between abstract, Table of controls, external section and discussion after the A18–A20 edits. |
| 74 | **Clean-clone check of the A19/A20 targets.** | — | Done 2026-11-17: identical outputs. The `seconds` field of the external results (the only non-reproducible bytes) was removed. |

## Review 8 — 2026-11-17 (line-by-line audit requested by Mohammed)

| # | Issue | Severity | Action |
|---|---|---|---|
| 75 | **Leakage in the Experiment 3 black box.** Lateness and non-submission of pre-cutoff windows used submissions made after the cutoff (1.5 % of windows). | Medium | Fixed (D-073), unit-tested, steps 10/44/56 re-run: black box 0.819 → 0.817; verdicts unchanged. It favoured the black box, so the earlier "interpretable vs black box" ratio was slightly conservative. |
| 76 | Core code re-read: agents (EXP/HYP/QHN/QHS, joint agents incl. sophisticated plan), likelihood counts, empirical Bayes (EM, posterior predictive), windows and effort levels, weekday bias, background process, external-test agents, simulation, recovery, demo. | — | No other defect found. Checked in particular: odd/even split by window rank within student; weekday bias and background estimated on fitting windows only; κ from pre-cutoff windows in Experiment 3; deadline day forces submission; late submissions censored. |
| 77 | Repository hygiene: no raw data, personal worklog, secrets or model identifiers tracked; largest tracked file 11 MB. | — | OK. |
| 78 | **"All analyses were pre-registered" was false** (abstract, introduction, limitations, short paper). | High | Checked every headline result against `prereg/hypotheses.md` and the git history; wording corrected, unregistered analyses listed at the end of the paper and in the README (D-075). |
| 79 | **Enrolments called students** (failure prediction, controls table). | Medium | Wording corrected; 25,039 distinct students. |
| 80 | "Stops right after", "students do their work on the day they hand it in", "only makes sense if": stronger than the data. ISILA abstract sentence counted five universities; three record submissions. | Medium | Reworded. |
| 81 | **Wrong base for the early hand-ins** (48 % instead of 65 %) in the explanation of Figure 2. | High | Computed on the figure's own sample by step 28 (D-077). |
| 82 | **"90 % of the performance"** compared two AUCs without their 0.5 floor. | High | Reported as 74 % of the gain over a coin toss; AUC defined in the text. |
| 83 | Row 4 of the controls table (+85.9) unexplained; "smaller" Supplemental Study; delays that only one group could have; short paper in dense jargon; demo with two contradictory results. | Medium | Fixed (D-077). |
