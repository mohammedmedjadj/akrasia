import numpy as np

from akrasia.simulate import (
    even_segments,
    qhs_expected_value,
    run_schedule,
    segments_from_positions,
)


def test_segments():
    assert even_segments(35, 1) == [35]
    assert sum(even_segments(35, 3)) == 35 and len(even_segments(35, 3)) == 3
    assert segments_from_positions(35, (10, 20)) == [10, 10, 15]


def test_run_schedule_outputs_in_range():
    rng = np.random.default_rng(0)
    th = {"disc": np.array([0.3, 1.0]), "f": np.array([0.05, 0.05]), "lam": np.array([50.0, 50.0])}
    r = run_schedule("QHN", th, 10.0, 21, even_segments(21, 3), 100, rng, 0.003)
    for k in ("completion", "mean_reward"):
        assert r[k].shape == (2,) and ((r[k] >= 0) & (r[k] <= 1)).all()


def test_free_effort_completes():
    """With almost no cost and near-deterministic choices every agent completes."""
    rng = np.random.default_rng(1)
    th = {"disc": np.array([0.5]), "f": np.array([0.0]), "lam": np.array([3000.0])}
    r = run_schedule("QHN", th, 5.0, 14, [14], 50, rng, 1e-6)
    assert r["completion"][0] == 1.0


def test_qhs_value_finite():
    th = {"disc": np.array([0.5, 0.9]), "f": np.array([0.05, 0.05]), "lam": np.array([30.0, 30.0])}
    W = qhs_expected_value(th, 10.0, 21, even_segments(21, 2), 0.003)
    assert np.isfinite(W).all()


def test_segment_bias_alignment():
    from akrasia.simulate import segment_bias
    b7 = np.arange(7, dtype=float)
    one = segment_bias(b7, 14, [14])[0]
    two = segment_bias(b7, 14, [7, 7])
    # the same calendar day gets the same bias whatever the schedule
    assert np.allclose(np.concatenate([two[0][::-1], two[1][::-1]]), one[::-1])


def test_interim_deadlines_help_precise_present_biased_agents():
    """O'Donoghue & Rabin direction: with precise choices and no start cost, three deadlines raise
    the reward of a strongly present-biased naive agent (Experiment 4 mechanism, prereg A8.1)."""
    rng = np.random.default_rng(2)
    th = {"disc": np.array([0.1]), "f": np.array([0.0]), "lam": np.array([3000.0])}
    r0 = run_schedule("QHN", th, 20.0, 35, even_segments(35, 1), 200, rng, 0.003)
    r2 = run_schedule("QHN", th, 20.0, 35, even_segments(35, 3), 200, rng, 0.003)
    assert r2["mean_reward"][0] > r0["mean_reward"][0] + 0.05
