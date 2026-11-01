import numpy as np

from akrasia import demo
from akrasia.config import load_config, path


def test_demo_runs_on_small_grid():
    cfg = load_config("models")
    for k in ("delta", "k", "beta"):
        cfg["grid"][k]["n"] = 4
    cfg["grid"]["f"]["n"] = 3
    cfg["grid"]["lam"]["n"] = 3
    levels = [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 2, 3, 3, 2]
    res = demo.analyse(levels, 13.0, cfg, path("app/does_not_exist.npz"))
    assert res["best_model"] in demo.MODELS
    assert abs(sum(v["model_prob"] for v in res["models"].values()) - 1) < 1e-9
    s = res["models"][res["best_model"]]
    th = {"disc": s["map"]["disc"], "f": s["map"]["f"], "lam": s["map"]["lam"]}
    assert demo.expected_curve(res["best_model"], th, levels, 13.0, cfg).shape == (15,)
    b = demo.deadline_benefit(res["best_model"], th, 13.0, cfg, n_runs=50)
    assert all(0 <= v <= 1 for v in b.values())
    assert isinstance(demo.profile_text(res["best_model"], s), str)
