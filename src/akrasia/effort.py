"""Assessment windows and daily effort levels (CLAUDE.md §5.1–5.2).

Output: one row per (student, presentation, assessment window) with the daily effort sequence in
chronological order (index 0 = first day of the window, i.e. tau = H-1; last index = deadline day,
tau = 0).
"""
from __future__ import annotations

import numpy as np
import polars as pl

from akrasia.data import connect, csv


def build_windows(cfg: dict) -> tuple[pl.DataFrame, dict]:
    """One window per distinct (presentation, deadline) of TMA/CMA assessments.

    Returns the windows and filter counts.
    """
    w = cfg["windows"]
    types = ", ".join(f"'{t}'" for t in w["assessment_types"])
    order = " ".join(f"WHEN '{t}' THEN {i}" for i, t in enumerate(w["representative_type_order"]))
    con = connect()
    df = con.sql(
        f"""
        WITH a AS (
            SELECT code_module, code_presentation, id_assessment, assessment_type,
                   CAST(date AS INTEGER) AS deadline, CAST(weight AS DOUBLE) AS weight
            FROM {csv('assessments')}
            WHERE assessment_type IN ({types}) AND date IS NOT NULL
        ), ranked AS (
            SELECT *,
                   row_number() OVER (PARTITION BY code_module, code_presentation, deadline
                                      ORDER BY weight DESC, CASE assessment_type {order} ELSE 99 END,
                                               id_assessment) AS rn,
                   count(*) OVER (PARTITION BY code_module, code_presentation, deadline) AS n_same_deadline
            FROM a
        ), rep AS (SELECT * FROM ranked WHERE rn = 1)
        SELECT code_module, code_presentation, id_assessment, assessment_type, weight, deadline,
               n_same_deadline,
               coalesce(lag(deadline) OVER (PARTITION BY code_module, code_presentation
                                            ORDER BY deadline) + 1, {w['first_window_start']}) AS start_raw
        FROM rep
        ORDER BY code_module, code_presentation, deadline
        """
    ).pl()
    n_assess = con.execute(
        f"SELECT count(*) FROM {csv('assessments')} WHERE assessment_type IN ({types}) AND date IS NOT NULL"
    ).fetchone()[0]
    df = df.with_columns(
        start=pl.max_horizontal(pl.col("start_raw"), pl.col("deadline") - w["h_max"] + 1),
        length_raw=pl.col("deadline") - pl.col("start_raw") + 1,
    ).with_columns(H=pl.col("deadline") - pl.col("start") + 1)
    counts = {
        "assessments_tma_cma_with_deadline": int(n_assess),
        "windows_distinct_deadlines": df.height,
        "windows_capped_at_h_max": int((df["length_raw"] > w["h_max"]).sum()),
    }
    df = df.filter(pl.col("H") >= w["h_min"])
    counts["windows_after_h_min"] = df.height
    df = df.with_columns(
        window_index=pl.col("deadline").rank("ordinal").over(["code_module", "code_presentation"]) - 1
    )
    return df, counts


def build_pairs(windows: pl.DataFrame, cfg: dict) -> tuple[pl.DataFrame, dict]:
    """(student, window) pairs with registration filters and assessment outcome."""
    w = cfg["windows"]
    con = connect()
    con.register("windows", windows.to_arrow())
    pairs = con.sql(
        f"""
        SELECT r.id_student, wi.*, CAST(r.date_registration AS INTEGER) AS date_registration,
               CAST(r.date_unregistration AS INTEGER) AS date_unregistration, i.final_result
        FROM {csv('studentRegistration')} r
        JOIN windows wi USING (code_module, code_presentation)
        JOIN {csv('studentInfo')} i USING (code_module, code_presentation, id_student)
        """
    ).pl()
    counts = {"pairs_all_registrations_x_windows": pairs.height}
    pairs = pairs.filter(
        pl.col("date_unregistration").is_null() | (pl.col("date_unregistration") > pl.col("deadline"))
    )
    counts["pairs_registered_until_deadline"] = pairs.height
    if w["require_registered_at_start"]:
        pairs = pairs.filter(
            pl.col("date_registration").is_not_null() & (pl.col("date_registration") <= pl.col("start"))
        )
        counts["pairs_registered_at_window_start"] = pairs.height
    sa = con.sql(
        f"""SELECT CAST(id_assessment AS BIGINT) AS id_assessment, CAST(id_student AS BIGINT) AS id_student,
                   CAST(date_submitted AS INTEGER) AS date_submitted, CAST(is_banked AS INTEGER) AS is_banked,
                   CAST(score AS DOUBLE) AS score
            FROM {csv('studentAssessment')}"""
    ).pl()
    pairs = pairs.with_columns(pl.col("id_assessment").cast(pl.Int64), pl.col("id_student").cast(pl.Int64))
    pairs = pairs.join(sa, on=["id_assessment", "id_student"], how="left")
    if w["drop_banked"]:
        pairs = pairs.filter(pl.col("is_banked").fill_null(0) == 0)
        counts["pairs_not_banked"] = pairs.height
    pairs = pairs.with_columns(
        submitted=pl.col("date_submitted").is_not_null(),
        submission_rel_deadline=pl.col("date_submitted") - pl.col("deadline"),
    )
    pairs = pairs.sort(["code_module", "code_presentation", "id_student", "deadline"]).with_row_index("pair_id")
    return pairs, counts


def daily_study_clicks(cfg: dict) -> pl.DataFrame:
    """Sum of study clicks per (module, presentation, student, day)."""
    types = ", ".join(f"'{t}'" for t in cfg["effort"]["study_activity_types"])
    con = connect()
    return con.sql(
        f"""
        SELECT sv.code_module, sv.code_presentation, CAST(sv.id_student AS BIGINT) AS id_student,
               CAST(sv.date AS INTEGER) AS day, CAST(sum(sv.sum_click) AS INTEGER) AS clicks
        FROM {csv('studentVle')} sv
        JOIN {csv('vle')} v USING (id_site, code_module, code_presentation)
        WHERE v.activity_type IN ({types})
        GROUP BY ALL
        """
    ).pl()


def tertile_cutoffs(nonzero: pl.DataFrame) -> dict[str, tuple[float, float]]:
    """Per-module 1/3 and 2/3 quantiles of non-zero daily study clicks."""
    out = {}
    for (module,), g in nonzero.group_by(["code_module"]):
        q1, q2 = np.quantile(g["clicks"].to_numpy(), [1 / 3, 2 / 3])
        out[module] = (float(q1), float(q2))
    return dict(sorted(out.items()))


def discretize(clicks: np.ndarray, q1: float, q2: float) -> np.ndarray:
    """0 = no click; 1 if clicks <= q1; 2 if <= q2; 3 otherwise. Negative values (padding) stay -1."""
    lvl = np.where(clicks <= 0, 0, np.where(clicks <= q1, 1, np.where(clicks <= q2, 2, 3)))
    return np.where(clicks < 0, -1, lvl).astype(np.int8)


def build_trajectories(cfg: dict) -> tuple[pl.DataFrame, dict, dict]:
    """Full pipeline: windows -> pairs -> daily clicks -> effort levels.

    Returns (trajectories, counts, cutoffs).
    """
    windows, counts = build_windows(cfg)
    pairs, c2 = build_pairs(windows, cfg)
    counts.update(c2)
    daily = daily_study_clicks(cfg)
    counts["student_days_with_study_clicks"] = daily.height

    # Long table of in-window clicks.
    keys = pairs.select("pair_id", "code_module", "code_presentation", "id_student", "start", "deadline")
    long = daily.join(keys, on=["code_module", "code_presentation", "id_student"], how="inner").filter(
        (pl.col("day") >= pl.col("start")) & (pl.col("day") <= pl.col("deadline"))
    ).with_columns(pos=(pl.col("day") - pl.col("start")).cast(pl.Int32))

    cutoffs = tertile_cutoffs(long.filter(pl.col("clicks") > 0).select("code_module", "clicks"))

    # Dense clicks matrix [n_pairs, h_max], -1 = outside window.
    h_max = cfg["windows"]["h_max"]
    n = pairs.height
    H = pairs["H"].to_numpy()
    clicks = np.full((n, h_max), -1, dtype=np.int32)
    clicks[np.arange(h_max)[None, :] < H[:, None]] = 0
    clicks[long["pair_id"].to_numpy(), long["pos"].to_numpy()] = long["clicks"].to_numpy()

    modules = pairs["code_module"].to_numpy()
    levels = np.full_like(clicks, -1, dtype=np.int8)
    for m, (q1, q2) in cutoffs.items():
        idx = modules == m
        levels[idx] = discretize(clicks[idx], q1, q2)

    effort_list = [levels[i, : H[i]].tolist() for i in range(n)]
    clicks_list = [clicks[i, : H[i]].tolist() for i in range(n)]
    traj = pairs.with_columns(
        effort=pl.Series(effort_list, dtype=pl.List(pl.Int8)),
        clicks=pl.Series(clicks_list, dtype=pl.List(pl.Int32)),
        total_effort=pl.Series([int(levels[i, : H[i]].sum()) for i in range(n)], dtype=pl.Int32),
        total_clicks=pl.Series([int(clicks[i, : H[i]].sum()) for i in range(n)], dtype=pl.Int64),
    )
    counts["pairs_final"] = traj.height
    counts["student_presentations_final"] = traj.select("code_module", "code_presentation", "id_student").unique().height
    counts["unique_students_final"] = traj["id_student"].n_unique()
    counts["windows_final"] = traj.select("code_module", "code_presentation", "deadline").unique().height
    counts["pairs_with_zero_study_clicks"] = int((traj["total_clicks"] == 0).sum())
    nz = levels[levels > 0]
    counts["level_shares_nonzero_days"] = {str(k): float((nz == k).mean()) for k in (1, 2, 3)}
    counts["share_zero_days"] = float((levels == 0).sum() / (levels >= 0).sum())
    return traj, counts, cutoffs
