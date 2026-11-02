"""Fast recovery check (small grid, 100 agents, loose thresholds) — CLAUDE.md §6.5."""
import numpy as np

from akrasia.policy_tables import table
from akrasia.recovery import parameter_recovery

CFG = {
    "e_max": 60, "t_max": 20,
    "grid": {
        "beta": {"kind": "lin", "lo": 0.1, "hi": 1.0, "n": 8},
        "c": {"kind": "geom", "lo": 1e-4, "hi": 0.03, "n": 6},
        "f": {"kind": "geom", "lo": 1e-3, "hi": 0.1, "n": 4, "include_zero": True},
        "lam": {"kind": "geom", "lo": 30.0, "hi": 1000.0, "n": 5},
    },
}


def test_qhn_recovery_small():
    tab, gr = table("QHN", 10.0, CFG)
    rng = np.random.default_rng(0)
    res = parameter_recovery("QHN", tab, gr, 10.0, np.array([20, 15, 10]), CFG, 100, 6, rng)
    assert res["params"]["c"]["pearson_r_sampling_scale"] > 0.5
    assert res["params"]["lam"]["pearson_r_sampling_scale"] > 0.3
    assert res["params"]["beta"]["pearson_r_sampling_scale"] > 0.3


def test_count_matrix_min_tau_drops_late_days():
    import numpy as np

    from akrasia.fit import count_matrix
    seq = [0, 1, 2, 0, 3]                       # τ = 4 … 0
    full = count_matrix(np.array([0]), [seq], 1, 5, 20)
    cut = count_matrix(np.array([0]), [seq], 1, 5, 20, min_tau=[2])
    assert full.sum() == 5 and cut.sum() == 3   # τ = 4, 3, 2 kept
