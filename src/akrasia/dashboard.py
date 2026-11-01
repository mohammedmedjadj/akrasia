"""Teacher dashboard prototype (CLAUDE.md §8.4).

Input (CSV, documented in docs/teacher_dashboard.md):
  activity.csv     student,day,clicks          (one row per student and active day; day = integer)
  assessments.csv  assessment,deadline         (deadline = integer day, same origin as activity)
Output per assessment: window, number of students, share of clicks in the last 3 days vs the
uniform baseline (the "last-minute rush"), share of students with a late-rush profile, and an
interim-deadline suggestion scaled from results/optimal_schedules.csv (simulation-based, indicative).
"""
from __future__ import annotations

import numpy as np
import polars as pl


def rush_report(activity: pl.DataFrame, assessments: pl.DataFrame, h_max: int = 35, last_days: int = 3,
                schedule_days_35: list[int] | None = None) -> pl.DataFrame:
    a = assessments.sort("deadline").with_columns(
        start=pl.max_horizontal(pl.col("deadline").shift(1).fill_null(-1) + 1, pl.col("deadline") - h_max + 1))
    rows = []
    for r in a.iter_rows(named=True):
        H = r["deadline"] - r["start"] + 1
        w = activity.filter((pl.col("day") >= r["start"]) & (pl.col("day") <= r["deadline"]))
        per = w.group_by("student").agg(
            total=pl.col("clicks").sum(),
            last=pl.col("clicks").filter(pl.col("day") > r["deadline"] - last_days).sum(),
            late=pl.col("clicks").filter(pl.col("day") > r["deadline"] - max(1, round(0.2 * H))).sum())
        tot = per["total"].sum()
        share = float(per["last"].sum() / tot) if tot else float("nan")
        baseline = min(last_days, H) / H
        late_rush = float((per["late"] / per["total"] >= 0.5).mean()) if per.height else float("nan")
        sugg = ""
        if schedule_days_35:
            sugg = " ".join(str(r["start"] + int(round(d * H / 35))) for d in schedule_days_35)
        rows.append({"assessment": r["assessment"], "window_start": r["start"], "deadline": r["deadline"], "H": H,
                     "n_students_active": per.height, "share_clicks_last_days": share, "uniform_baseline": baseline,
                     "rush_ratio": share / baseline if baseline else float("nan"),
                     "share_students_half_effort_in_last_20pct": late_rush,
                     "suggested_interim_deadlines_days": sugg})
    return pl.DataFrame(rows)


def most_common_schedule(optimal: pl.DataFrame) -> list[int]:
    """Interim days of the schedule that is optimal for the largest number of profiles."""
    s = optimal.filter(pl.col("best_schedule_interim_days").is_not_null())
    if s.height == 0:
        return []
    top = s.group_by("best_schedule_interim_days").len().sort("len", descending=True)["best_schedule_interim_days"][0]
    return [int(x) for x in str(top).split()] if top else []


def example_inputs(seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Small synthetic example (for the docs and tests; not real students)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(30):
        for d in range(70):
            to_deadline = (34 - d) % 35
            p = 0.15 + 0.6 * (to_deadline < 3) if s % 2 else 0.3
            if rng.random() < p:
                rows.append((f"s{s:02d}", d, int(rng.integers(1, 20))))
    act = pl.DataFrame(rows, schema=["student", "day", "clicks"], orient="row")
    return act, pl.DataFrame({"assessment": ["A1", "A2"], "deadline": [34, 69]})
