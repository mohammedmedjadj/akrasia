# One target per pipeline step (CLAUDE.md §1.5). Run `make all` from a clean clone.
PY := uv run python

.PHONY: all install data zm_data features exp1 recovery fit compare predict validate simulate hier exp5 paper readme app test clean

all: data features exp1 zm_data recovery fit compare predict validate simulate hier exp5 paper readme test

install:
	uv sync --extra jax --extra app

data:            ## download OULAD + raw counts
	$(PY) scripts/01_download.py

zm_data:         ## download Zhang & Ma (2024) OSF data + reproduce n = 84
	$(PY) scripts/02_download_zm.py
	$(PY) scripts/05_zm_sample.py

features:        ## build effort trajectories
	$(PY) scripts/03_trajectories.py

exp1:            ## Experiment 1 figures and numbers
	$(PY) scripts/04_exp1.py

recovery:        ## parameter + model recovery (§6.5) — must pass before fitting
	$(PY) scripts/06_recovery.py

fit:             ## fit the four agents to every student (resumable)
	$(PY) scripts/07_fit.py

compare:         ## Experiment 2
	$(PY) scripts/08_exp2.py

validate:        ## Zhang & Ma validation
	$(PY) scripts/09_validate_zm.py

predict:         ## Experiment 3
	$(PY) scripts/10_exp3.py

simulate:        ## Experiment 4 (simulation)
	$(PY) scripts/11_exp4.py

hier:            ## hierarchical (empirical Bayes) model, posterior predictive check, demo priors
	$(PY) scripts/12_hierarchical.py

exp5:            ## Experiment 5 (JAX)
	$(PY) scripts/13_exp5.py

paper:           ## numbers.tex for the paper + Overleaf zip (compile on Overleaf / with LaTeX)
	$(PY) scripts/14_paper_numbers.py
	$(PY) scripts/16_overleaf.py

readme:          ## fill README key results from results/
	$(PY) scripts/15_readme.py

app:
	uv run streamlit run app/streamlit_app.py

test:
	uv run pytest -q

clean:
	rm -rf data/processed/*.parquet data/cache results/partial
