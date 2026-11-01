"""Teacher dashboard prototype: python scripts/teacher_dashboard.py activity.csv assessments.csv [out.csv]

Without arguments, runs on a small synthetic example. See docs/teacher_dashboard.md.
"""
import sys

import polars as pl

from akrasia.config import path
from akrasia.dashboard import example_inputs, most_common_schedule, rush_report

if __name__ == "__main__":
    if len(sys.argv) >= 3:
        act, ass = pl.read_csv(sys.argv[1]), pl.read_csv(sys.argv[2])
    else:
        act, ass = example_inputs()
        print("(synthetic example — not real students)")
    opt = path("results/optimal_schedules.csv")
    sched = most_common_schedule(pl.read_csv(opt)) if opt.exists() else []
    rep = rush_report(act, ass, schedule_days_35=sched)
    with pl.Config(tbl_cols=-1, tbl_width_chars=200):
        print(rep)
    if len(sys.argv) >= 4:
        rep.write_csv(sys.argv[3])
