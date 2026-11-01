from datetime import date, timedelta

import polars as pl

from akrasia import selfexp


def test_windows_and_levels():
    d1, d2 = date(2026, 11, 20), date(2026, 12, 10)
    rows = [(d1 - timedelta(days=i), "ACT", 30 * (i < 3) + 10, d1) for i in range(10)]
    rows += [(d2 - timedelta(days=i), "ACT", 60 if i < 2 else 0, d2) for i in range(5)]
    df = pl.DataFrame(rows, schema=["date", "task", "minutes", "deadline_date"], orient="row")
    w = selfexp.windows(df)
    assert len(w) == 2 and len(w[0]["minutes"]) == 35 and len(w[1]["minutes"]) == 20
    lv = selfexp.to_levels(w)
    assert lv[0][-1] > 0 and max(max(x) for x in lv) <= 3
