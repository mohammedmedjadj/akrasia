"""The demo compares a drawing with these reference distributions (scripts/62_demo_reference.py)."""
import json

import numpy as np

from akrasia.config import path


def test_reference_is_consistent():
    ref = json.loads(path("results/demo_reference.json").read_text())
    for n in ("14", "21", "28", "35"):
        r = ref[n]
        assert len(r["mean_cumulative_share"]) == int(n)
        assert np.all(np.diff(r["mean_cumulative_share"]) >= 0) and abs(r["mean_cumulative_share"][-1] - 1) < 1e-3
        assert len(r["last3_percentiles"]) == 101 and np.all(np.diff(r["last3_percentiles"]) >= 0)
        assert abs(sum(r["last3_histogram_5pct_bins"]) - 1) < 1e-3
        assert abs(r["last3_percentiles"][50] - r["last3_median"]) < 1e-4
