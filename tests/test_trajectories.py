"""Invariants of the committed processed trajectories (skipped if the parquet is absent)."""
import polars as pl
import pytest

from akrasia.config import load_config, path

P = path("data/processed/trajectories.parquet")
pytestmark = pytest.mark.skipif(not P.exists(), reason="trajectories.parquet not built")


@pytest.fixture(scope="module")
def traj():
    return pl.read_parquet(P)


def test_window_lengths(traj):
    w = load_config("data")["windows"]
    assert traj["H"].min() >= w["h_min"] and traj["H"].max() <= w["h_max"]
    assert (traj["effort"].list.len() == traj["H"]).all()
    assert (traj["clicks"].list.len() == traj["H"]).all()


def test_effort_levels_range(traj):
    flat = traj["effort"].explode()
    assert flat.min() >= 0 and flat.max() <= 3


def test_registered_through_window(traj):
    assert ((traj["date_unregistration"].is_null()) | (traj["date_unregistration"] > traj["deadline"])).all()
    assert (traj["date_registration"] <= traj["start"]).all()


def test_one_row_per_student_window(traj):
    assert traj.select("code_module", "code_presentation", "id_student", "deadline").is_duplicated().sum() == 0


def test_raw_features_ignore_submissions_after_cutoff():
    """Experiment 3: a submission made on or after the cutoff day is unknown at the cutoff (no leakage)."""
    import polars as pl

    from akrasia.predict import raw_features
    t = pl.DataFrame({"code_module": ["AAA"] * 2, "code_presentation": ["2013J"] * 2, "id_student": [1, 2],
                      "start": [60, 60], "deadline": [90, 90], "H": [31, 31],
                      "effort": [[1] * 31, [1] * 31], "total_effort": [31, 31], "total_clicks": [31, 31],
                      "submitted": [True, True], "submission_rel_deadline": [5, 20]})
    f = raw_features(t, 100).sort("id_student")
    assert f["share_not_submitted"].to_list() == [0.0, 1.0]
    assert f["mean_lateness"].to_list() == [5.0, 0.0]          # unknown lateness is filled with 0, like other gaps
