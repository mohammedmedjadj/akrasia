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
