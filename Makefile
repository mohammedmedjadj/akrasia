# One target per pipeline step (CLAUDE.md §1.5). Run `make all` from a clean clone.
PY := uv run python

.PHONY: all install data features exp1 zm_data recovery fit compare predict simulate validate paper app test clean

all: data features exp1 zm_data test

install:
	uv sync

data:            ## download OULAD + raw counts
	$(PY) scripts/01_download.py

zm_data:         ## download Zhang & Ma (2024) OSF data + reproduce n = 84
	$(PY) scripts/02_download_zm.py
	$(PY) scripts/05_zm_sample.py

features:        ## build effort trajectories
	$(PY) scripts/03_trajectories.py

recovery:        ## parameter + model recovery (§6.5)
	$(PY) scripts/06_recovery.py

exp1:            ## Experiment 1 figures and numbers
	$(PY) scripts/04_exp1.py

fit compare predict simulate validate paper app:
	@echo "target '$@' not implemented yet (see PROGRESS.md)"; exit 1

test:
	uv run pytest -q

clean:
	rm -rf data/processed/*.parquet results/partial
