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


def test_optimal_schedule_lookup(tmp_path):
    p = tmp_path / "opt.csv"
    p.write_text("model,quintile,disc,f,lam,kappa,best_schedule_interim_days,n_deadlines,completion_best,completion_single\n"
                 "QHN,0,0.2,0.1,10,13,10 20,3,0.5,0.3\nQHN,1,0.8,0.1,10,13,,1,0.9,0.9\n")
    r = demo.optimal_schedule("QHN", 0.25, p)
    assert r["interim_days"] == [10, 20] and r["n_deadlines"] == 3
    assert demo.optimal_schedule("QHN", 0.9, p)["interim_days"] == []
    assert demo.optimal_schedule("EXP", 0.9, p) is None


def test_joint_analysis_runs_and_normalises():
    import yaml
    cfg3 = yaml.safe_load(path("configs/models_v3b.yaml").read_text())
    pp = path("results/priors_v3b.npz")
    if not pp.exists():
        return
    levels = [0] * 20 + [1, 0, 0, 2, 3, 3, 2, 0]
    r = demo.analyse_joint(levels, 2, 13.0, cfg3, pp)
    assert abs(sum(v["model_prob"] for v in r["models"].values()) - 1) < 1e-9
    assert 0 < r["models"]["QHN"]["post_mean_disc"] <= 1


def test_joint_analysis_free_precision_agents():
    import yaml
    specs = {"EXP": (yaml.safe_load(path("configs/models_v3bcs.yaml").read_text()), path("results/priors_v3bcs.npz")),
             "QHN": (yaml.safe_load(path("configs/models_v3bcs_qhn.yaml").read_text()), path("results/priors_v3bcsq.npz"))}
    if not all(pp.exists() for _, pp in specs.values()):
        return
    levels = [0] * 20 + [1, 0, 0, 2, 3, 3, 2, 0]
    r = demo.analyse_joint(levels, 2, 13.0, specs["QHN"][0], specs["QHN"][1], specs=specs)
    assert abs(sum(v["model_prob"] for v in r["models"].values()) - 1) < 1e-9
    assert 0 < r["models"]["QHN"]["post_mean_disc"] <= 1 and 1 <= r["models"]["QHN"]["post_mean_log10_lam_s"] <= 4
