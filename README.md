# Akrasia — a computational model of procrastination

> "I built 32,593 virtual students, each calibrated on a real student's daily study activity, and use
> them as a flight simulator for motivation: to understand why we put things off, and to test what
> actually helps before trying it on people."

**Status: work in progress (Day 1 — data).** See `PROGRESS.md`.

## Reproduce

```bash
uv sync
make data features exp1
```

## Data attribution

This project uses the Open University Learning Analytics Dataset (OULAD): Kuzilek, J., Hlosta, M.,
& Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171.
https://doi.org/10.1038/sdata.2017.171 — licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). `data/processed/trajectories.parquet` is a derived
work (daily study-click aggregates per student and assessment window).
