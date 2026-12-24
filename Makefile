# One target per pipeline step (CLAUDE.md §1.5). Model v2. Run `make all` from a clean clone
# (≈ 3–4 h on 4 CPUs; long steps are resumable through data/cache/).
PY := uv run python

.PHONY: arxiv fresh replication sophistication all install data zm_data features exp1 resources recovery fit ablations compare validate predict session5 external \
        simulate ppc poprec exp5 robustness subtrunc datadesign numpyro mechanism identification stakes submission ceiling dday reliability v3 v3b presentbias drift session5 external paper readme app test clean

all: data features exp1 resources zm_data recovery fit ablations compare validate predict simulate ppc poprec exp5 robustness subtrunc datadesign numpyro mechanism identification stakes submission ceiling dday reliability v3 v3b presentbias drift session5 freeprecision gridcontrol external replication sophistication paper readme demoref test

install:
	uv sync --extra jax --extra app --extra bayes

data:            ## download OULAD + raw counts
	$(PY) scripts/01_download.py

zm_data:         ## download Zhang & Ma (2024) OSF data + reproduce n = 84
	$(PY) scripts/02_download_zm.py
	$(PY) scripts/05_zm_sample.py

features:        ## build effort trajectories
	$(PY) scripts/03_trajectories.py

exp1:            ## Experiment 1 figures and numbers (+ submission timing)
	$(PY) scripts/04_exp1.py

resources:       ## clicks by resource type vs days to deadline
	$(PY) scripts/17_resource_types.py

recovery:        ## parameter + model recovery (§6.5), v2 and fifth model — before fitting
	$(PY) scripts/06_recovery.py
	$(PY) scripts/19_recovery_urg.py

fit:             ## fit the four agents (main, v2) — writes results/fits.parquet, app/priors.npz
	$(PY) scripts/07_fit.py --variant main

ablations:       ## pre-registered ablations (H6, H7) and fifth model URG (A6)
	$(PY) scripts/07_fit.py --variant nobias
	$(PY) scripts/07_fit.py --variant delta1
	$(PY) scripts/07_fit.py --variant urg

compare:         ## Experiment 2 (population level)
	$(PY) scripts/08_exp2.py

validate:        ## Zhang & Ma recovery + validation
	$(PY) scripts/09_validate_zm.py

predict:         ## Experiment 3
	$(PY) scripts/10_exp3.py

simulate:        ## Experiment 4 (simulation)
	$(PY) scripts/11_exp4.py

ppc:             ## generative posterior predictive check (Figure 3)
	$(PY) scripts/12_ppc.py

poprec:          ## post-fit population-level recovery (prereg A5)
	$(PY) scripts/18_population_recovery.py

exp5:            ## Experiment 5 (JAX)
	$(PY) scripts/13_exp5.py

robustness:      ## grid adequacy (L-BFGS) and sensitivity to c
	$(PY) scripts/20_grid_refinement.py
	$(PY) scripts/21_c_sensitivity.py

subtrunc:        ## submission-aware robustness (prereg A7)
	$(PY) scripts/07_fit.py --variant subtrunc
	$(PY) scripts/24_subtrunc_compare.py

datadesign:      ## how much data per student would identify present bias (simulation, 3 replicates)
	$(PY) scripts/23_data_design.py

numpyro:         ## parametric hierarchical model (EXP on GGG and AAA, 3 subsamples, ≈ 10 min; DECISIONS D-042, D-048)
	NP_MODULES=GGG,AAA NP_MODELS=EXP NP_REPS=3 NP_N_UNITS=200 NP_WARMUP=200 NP_SAMPLES=200 $(PY) scripts/22_numpyro.py

mechanism:       ## why interim deadlines help or hurt simulated agents; choice regime of fitted populations (A8)
	$(PY) scripts/25_exp4_mechanism.py

identification:  ## Fisher information / Cramér–Rao bound for β (A8)
	$(PY) scripts/27_identification.py

stakes:          ## deadline-day dip, submission-aligned effort, assessment weight (descriptive, A8)
	$(PY) scripts/28_deadline_stakes.py

submission:      ## can submission-choice agents reproduce submission timing? (exploratory, model v3 design)
	$(PY) scripts/30_submission_explore.py

ceiling:         ## flexible predictive ceiling for daily effort (LightGBM, ≈ 30 min; A8)
	$(PY) scripts/29_ceiling.py

dday:            ## deadline-day term variant (A8): fit (≈ 40 min) + comparison with v2 main
	$(PY) scripts/07_fit.py --variant dday
	$(PY) scripts/31_dday_compare.py

reliability:     ## split-half reliability of EB parameters, observed vs model-implied (A8, ≈ 30 min)
	$(PY) scripts/26_reliability.py

v3:              ## model v3 candidate (effort + submission): recovery, fit (≈ 15 min), comparison, grid control (A9)
	$(PY) scripts/32_recovery_v3.py
	$(PY) scripts/33_fit_v3.py
	$(PY) scripts/34_compare_v3.py
	$(PY) scripts/35_v3_grid_control.py

v3b:             ## v3 + background activity (A10): recovery, fit, comparison
	$(PY) scripts/32_recovery_v3.py --config configs/models_v3b.yaml --tag v3b
	$(PY) scripts/33_fit_v3.py --config configs/models_v3b.yaml --tag v3b
	$(PY) scripts/34_compare_v3.py --config configs/models_v3b.yaml --tag v3b

presentbias:     ## present bias under v3b (A11, A12): fitted-regime recovery, free-cost controls, decision rule
	$(PY) scripts/37_recovery_v3b_fitted.py
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bc.yaml --tag v3bc
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bc_qhn.yaml --tag v3bcq
	$(PY) scripts/38_present_bias_v3b.py
	$(PY) scripts/39_present_bias_nested.py
	$(PY) scripts/40_present_bias_recovery_all.py
	$(PY) scripts/41_model_progression.py

drift:           ## behaviour drift over a presentation (descriptive)
	$(PY) scripts/36_drift.py

session5:        ## frozen joint model, prereg A13 + A16: recovery all modules, hyperbolic control, cohort refits, prediction, interim deadlines, grid edge (≈ 2.5 h)
	$(PY) scripts/37_recovery_v3b_fitted.py
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bc_hyp.yaml --tag v3bch
	$(PY) scripts/33_fit_v3.py --config configs/models_v3b.yaml --tag v3b_2013 --models QHN --presentations 2013B,2013J
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bc.yaml --tag v3bc_2013 --presentations 2013B,2013J
	$(PY) scripts/33_fit_v3.py --config configs/models_v3b.yaml --tag v3b_2014 --models QHN --presentations 2014B,2014J
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bc.yaml --tag v3bc_2014 --presentations 2014B,2014J
	$(PY) scripts/49_present_bias_controls.py
	$(PY) scripts/44_predict_v3b.py
	$(PY) scripts/47_exp4_v3b.py
	$(PY) scripts/33_fit_v3.py --config configs/models_v3b_lowbeta.yaml --tag v3b_lowbeta
	$(PY) scripts/50_lowbeta_check.py

freeprecision:   ## prereg A17: free submission precision for every agent — fits, recovery, false alarms, hyperbolic, cohorts, equal-parameter form test, prediction, interim deadlines (≈ 3.5 h; one fit at a time)
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs.yaml --tag v3bcs
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs_qhn.yaml --tag v3bcsq
	$(PY) scripts/53_recovery_free_lam_s.py
	$(PY) scripts/54_present_bias_recovery_free_lam_s.py
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs_hyp.yaml --tag v3bcsh
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs_qhn.yaml --tag v3bcsq_2013 --presentations 2013B,2013J
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs.yaml --tag v3bcs_2013 --presentations 2013B,2013J
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs_qhn.yaml --tag v3bcsq_2014 --presentations 2014B,2014J
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs.yaml --tag v3bcs_2014 --presentations 2014B,2014J
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs_qhn1.yaml --tag v3bcsq1
	$(PY) scripts/55_free_lam_s_controls.py
	$(PY) scripts/56_predict_free_lam_s.py
	$(PY) scripts/57_exp4_free_lam_s.py

fresh:           ## force resumable steps to recompute: steps 53, 54 and 58 resume from their results file, fits from data/cache
	rm -f results/recovery_free_lam_s.json results/present_bias_recovery_free_lam_s.json results/offgrid_false_alarm.json results/sophistication.json
	rm -rf data/cache

gridcontrol:     ## prereg A18: grid range/resolution — off-grid false alarms, wide exponential agent (streamed), comparison table
	$(PY) scripts/58_offgrid_false_alarm.py
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcsw.yaml --tag v3bcsw --stream
	$(PY) scripts/52_submission_precision.py

external:        ## randomized deadline experiment (Hyndman & Bisin 2026; prereg A14, A15): download, test, bootstrap, figure
	$(PY) scripts/45_hb_download.py
	$(PY) scripts/46_hb_test.py main
	$(PY) scripts/46_hb_test.py supp
	$(PY) scripts/48_hb_bootstrap.py
	$(PY) scripts/46_hb_test.py main wide
	$(PY) scripts/46_hb_test.py supp wide
	$(PY) scripts/48_hb_bootstrap.py wide
	$(PY) scripts/51_external_figure.py

sophistication:  ## prereg A20: sophisticated vs naive (noise-aware) β-δ joint agents and noise-aware exponential (≈ 1.5 h)
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs_qhs.yaml --tag v3bcsqs
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs_qhnsoft.yaml --tag v3bcsqn
	$(PY) scripts/33_fit_v3.py --config configs/models_v3bcs_expsoft.yaml --tag v3bcse
	$(PY) scripts/60_sophistication.py

replication:     ## prereg A19: rush to submission in an independent dataset (ISILA xAPI logs, Zenodo, CC BY 4.0; descriptive)
	$(PY) scripts/59_isila_replication.py

paper:           ## numbers.tex + Overleaf zip (compile on Overleaf / with LaTeX)
	$(PY) scripts/14_paper_numbers.py
	$(PY) scripts/16_overleaf.py

arxiv:           ## source package for arXiv (needs pdflatex + bibtex): paper/akrasia_arxiv.tar.gz
	$(PY) scripts/61_arxiv_package.py

demoref:         ## reference distributions for the demo
	$(PY) scripts/62_demo_reference.py

readme:          ## fill README key results from results/
	$(PY) scripts/15_readme.py

app:
	uv run streamlit run app/streamlit_app.py

test:
	uv run pytest -q

clean:
	rm -rf data/processed/*.parquet data/cache results/partial
