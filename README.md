# Akrasia — a computational model of procrastination

> "I built 32,593 virtual students, each calibrated on a real student's daily study activity, and use
> them as a flight simulator for motivation: to understand why we put things off, and to test what
> actually helps before trying it on people."

**Status: work in progress — Day 1 (data) done.** See `PROGRESS.md` for what is done and what is next,
`DECISIONS.md` for every methodological default, and `prereg/hypotheses.md` for the pre-registered
hypotheses.

## What is here so far

- `data/processed/trajectories.parquet`: daily study-effort sequences (levels 0–3) of OULAD students
  in the up-to-35-day window before each assessment deadline.
- Experiment 1 (descriptive): `figures/fig1_mean_effort_by_tau.pdf` (effort rises towards each
  deadline) and `figures/fig1b_trajectory_clusters.pdf` (two profiles of cumulative effort). Numbers
  in `results/exp1_*.csv|json`.

![Figure 1](figures/fig1_mean_effort_by_tau.png)

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and internet access (Figshare, OSF).

```bash
uv sync
make data features exp1 zm_data
uv run pytest -q
```

## Data attribution

This project uses the Open University Learning Analytics Dataset (OULAD): Kuzilek, J., Hlosta, M.,
& Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171.
https://doi.org/10.1038/sdata.2017.171 — licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). `data/processed/trajectories.parquet` is a derived
work (daily study-click aggregates per student and assessment window).

The validation uses data from Zhang, P. Y., & Ma, W. J. (2024). Temporal discounting predicts
procrastination in the real world. *Scientific Reports*, 14, 14642,
https://doi.org/10.1038/s41598-024-65110-4, shared on OSF (https://osf.io/z548y/). Those files are
downloaded by `scripts/02_download_zm.py` and are not redistributed here.
