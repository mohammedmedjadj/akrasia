# Teacher dashboard (prototype)

`scripts/teacher_dashboard.py` measures the last-minute rush before each deadline of a course and
suggests interim deadlines. It is a prototype: the suggestion comes from **simulations** of agents
calibrated on OULAD (Experiment 4), not from evidence that the schedule helps real students.

## Input format

`activity.csv` — one row per student and active day:

| column | type | meaning |
|---|---|---|
| student | string | anonymous student id |
| day | integer | day index (same origin as the deadlines, e.g. days since course start) |
| clicks | integer | amount of study activity that day (clicks, minutes, pages…) |

`assessments.csv` — one row per deadline:

| column | type | meaning |
|---|---|---|
| assessment | string | name |
| deadline | integer | day of the deadline |

## Output (one row per assessment)

- `window_start`, `deadline`, `H`: the study window (starts the day after the previous deadline, at
  most 35 days).
- `share_clicks_last_days`: share of all activity in the window that happened in the last 3 days;
  `uniform_baseline` = 3/H; `rush_ratio` = their ratio (1 = no rush).
- `share_students_half_effort_in_last_20pct`: share of active students who did at least half of
  their window's activity in its last 20 %.
- `suggested_interim_deadlines_days`: the most frequently optimal schedule in
  `results/optimal_schedules.csv`, rescaled to this window.

## Usage

```bash
uv run python scripts/teacher_dashboard.py activity.csv assessments.csv report.csv
uv run python scripts/teacher_dashboard.py          # synthetic example
```
