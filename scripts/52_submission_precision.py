"""Step 52: does the present-bias signal of the joint model survive a free submission precision? (prereg A17)

With h = 0 the submission logit of the β-δ joint agent is λ_s · β · (δ^τ R − δ G): β scales the submission
precision. In v3b and in the EXPc control λ_s was fixed at 3,000, so β could act as a free submission
precision that the exponential agent lacked. Here both agents have λ_s free on {30, …, 3,000} and c free
(EXPcs: results/fits_v3bcs.parquet; QHNcs: results/fits_v3bcsq.parquet).

A17 decision rule (fixed before fitting): the claim that present bias beats exponential discounting in the
joint model is kept only if QHNcs − EXPcs > 0 on held-out joint log-likelihood with a paired-bootstrap 95 %
CI excluding 0. Also reported: the same on effort-only held-out log-likelihood, per module, the gain of each
agent from freeing λ_s, and where the fitted populations put β and λ_s.
Output: results/submission_precision.json.
"""
import numpy as np
import polars as pl
import yaml

from akrasia.config import path
from akrasia.data import save_json
from akrasia.stopfit import grid_stop

KEYS = ["code_module", "code_presentation", "id_student"]


def paired(a, b, days, rng, n_boot=2000):
    d = a - b
    idx = (rng.integers(0, d.size, d.size) for _ in range(n_boot))
    boot = np.array([d[i].sum() / days[i].sum() for i in idx])
    return {"diff_ll_per_day": float(d.sum() / days.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "share_students_first_better": float(np.mean(d > 0)), "n_units": int(d.size)}


def load(tag, model):
    f = pl.read_parquet(path(f"results/fits_{tag}.parquet")).filter(
        (pl.col("model") == model) & (pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    return f.select(KEYS + ["days_test"] + [pl.col(c).alias(f"{c}_{tag}") for c in ("eb_ll_test_joint", "eb_ll_test_effort")])


def population(tag, model, cfg_file):
    """Population (EB prior) summaries per module: mean β (QHN), mass at the lowest β, mean log10 λ_s,
    mass at each λ_s value."""
    gr = grid_stop(model, yaml.safe_load(path(cfg_file).read_text()))
    pri = np.load(path(f"results/priors_{tag}.npz"))
    out = {}
    for k in sorted(f for f in pri.files if f.endswith(f"_{model}")):
        pi = pri[k].astype(np.float64)
        pi /= pi.sum()
        ls = gr["lam_s"]
        s = {"mean_log10_lam_s": float(pi @ np.log10(ls)),
             "lam_s_mass": {str(int(v)): float(pi[ls == v].sum()) for v in np.unique(ls)}}
        if model == "QHN":
            b = gr["disc"]
            s.update(mean_beta=float(pi @ b), mass_beta_min=float(pi[b <= b.min() + 1e-9].sum()),
                     mass_beta_1=float(pi[b >= 0.999].sum()),
                     mean_beta_x_lam_s_log10=float(pi @ np.log10(b * ls)))
        else:
            s.update(mean_delta=float(pi @ gr["disc"]))
        out[k[:3]] = s
    return out


if __name__ == "__main__":
    rng = np.random.default_rng([20261109, 52])
    q, e = load("v3bcsq", "QHN"), load("v3bcs", "EXP")
    j = q.join(e.drop("days_test"), on=KEYS)
    days = j["days_test"].to_numpy()
    col = lambda c: j[c].to_numpy()
    out = {"n_units": j.height,
           "joint_per_day": {"QHNcs": float(col("eb_ll_test_joint_v3bcsq").sum() / days.sum()),
                             "EXPcs": float(col("eb_ll_test_joint_v3bcs").sum() / days.sum())},
           "effort_per_day": {"QHNcs": float(col("eb_ll_test_effort_v3bcsq").sum() / days.sum()),
                              "EXPcs": float(col("eb_ll_test_effort_v3bcs").sum() / days.sum())},
           "QHNcs_minus_EXPcs_joint": paired(col("eb_ll_test_joint_v3bcsq"), col("eb_ll_test_joint_v3bcs"), days, rng),
           "QHNcs_minus_EXPcs_effort": paired(col("eb_ll_test_effort_v3bcsq"), col("eb_ll_test_effort_v3bcs"), days, rng),
           "modules": {}}
    for mod in sorted(j["code_module"].unique().to_list()):
        m = (j["code_module"] == mod).to_numpy()
        out["modules"][mod] = {
            "joint": paired(col("eb_ll_test_joint_v3bcsq")[m], col("eb_ll_test_joint_v3bcs")[m], days[m], rng),
            "effort": paired(col("eb_ll_test_effort_v3bcsq")[m], col("eb_ll_test_effort_v3bcs")[m], days[m], rng)}
    # gains from freeing λ_s (same students)
    for name, (new, old) in {"EXP_free_lam_s_gain": (("v3bcs", "EXP"), ("v3bc", "EXP")),
                             "QHN_free_lam_s_gain_vs_v3bcq": (("v3bcsq", "QHN"), ("v3bcq", "QHN")),
                             "QHN_free_lam_s_gain_vs_lowbeta": (("v3bcsq", "QHN"), ("v3b_lowbeta", "QHN"))}.items():
        if not path(f"results/fits_{old[0]}.parquet").exists():
            continue
        a, b = load(*new), load(*old)
        jj = a.join(b.drop("days_test"), on=KEYS)
        out[name] = paired(jj[f"eb_ll_test_joint_{new[0]}"].to_numpy(), jj[f"eb_ll_test_joint_{old[0]}"].to_numpy(),
                           jj["days_test"].to_numpy(), rng)
    out["population"] = {"QHNcs": population("v3bcsq", "QHN", "configs/models_v3bcs_qhn.yaml"),
                         "EXPcs": population("v3bcs", "EXP", "configs/models_v3bcs.yaml")}
    # audit (A18): share of the fitted β-δ mass whose today-values c/β, f/β, λβ lie outside the EXPcs grid's range
    gq = grid_stop("QHN", yaml.safe_load(path("configs/models_v3bcs_qhn.yaml").read_text()))
    ge = grid_stop("EXP", yaml.safe_load(path("configs/models_v3bcs.yaml").read_text()))
    pq_ = np.load(path("results/priors_v3bcsq.npz"))
    outside = ((gq["c"] / gq["disc"] > ge["c"].max() * 1.01) | (gq["f"] / gq["disc"] > ge["f"].max() * 1.01)
               | (gq["lam"] * gq["disc"] < ge["lam"].min() * 0.99))
    out["mass_outside_EXPcs_range"] = {}
    for k in sorted(f for f in pq_.files if f.endswith("_QHN")):
        pi = pq_[k].astype(np.float64)
        out["mass_outside_EXPcs_range"][k[:3]] = float(pi[outside].sum() / pi.sum())
    pq = out["population"]["QHNcs"]
    out["population_mean"] = {"QHNcs_mean_beta": float(np.mean([v["mean_beta"] for v in pq.values()])),
                              "QHNcs_mass_beta_min": float(np.mean([v["mass_beta_min"] for v in pq.values()])),
                              "QHNcs_mass_beta_1": float(np.mean([v["mass_beta_1"] for v in pq.values()])),
                              "QHNcs_mean_log10_lam_s": float(np.mean([v["mean_log10_lam_s"] for v in pq.values()])),
                              "EXPcs_mean_log10_lam_s": float(np.mean([v["mean_log10_lam_s"]
                                                                       for v in out["population"]["EXPcs"].values()]))}
    d = out["QHNcs_minus_EXPcs_joint"]
    out["n_modules_joint_positive"] = sum(v["joint"]["diff_ll_per_day"] > 0 for v in out["modules"].values())
    out["n_modules_joint_ci_above_0"] = sum(v["joint"]["ci95"][0] > 0 for v in out["modules"].values())
    out["prereg_A17"] = {"QHNcs_beats_EXPcs_joint_ci_above_0": bool(d["ci95"][0] > 0),
                         "claim_kept": bool(d["ci95"][0] > 0)}
    # A18.2: wide exponential agent (superset grid reaching the β-δ agent's today-values c/β, f/β, λβ)
    if path("results/fits_v3bcsw.parquet").exists():
        import json
        w = load("v3bcsw", "EXP")
        jw = q.join(w.drop("days_test"), on=KEYS).join(e.drop("days_test"), on=KEYS)
        dw = jw["days_test"].to_numpy()
        cw = lambda c: jw[c].to_numpy()
        a18 = {"n_units": jw.height,
               "QHNcs_minus_EXPw_joint": paired(cw("eb_ll_test_joint_v3bcsq"), cw("eb_ll_test_joint_v3bcsw"), dw, rng),
               "QHNcs_minus_EXPw_effort": paired(cw("eb_ll_test_effort_v3bcsq"), cw("eb_ll_test_effort_v3bcsw"), dw, rng),
               "EXPw_minus_EXPcs_joint": paired(cw("eb_ll_test_joint_v3bcsw"), cw("eb_ll_test_joint_v3bcs"), dw, rng),
               "modules": {}}
        for mod in sorted(jw["code_module"].unique().to_list()):
            m = (jw["code_module"] == mod).to_numpy()
            a18["modules"][mod] = paired(cw("eb_ll_test_joint_v3bcsq")[m], cw("eb_ll_test_joint_v3bcsw")[m], dw[m], rng)
        a18["n_modules_ci_above_0"] = sum(v["ci95"][0] > 0 for v in a18["modules"].values())
        og = path("results/offgrid_false_alarm.json")
        og = json.loads(og.read_text()) if og.exists() else {}
        a18["prereg_A18"] = {"QHNcs_beats_EXPw_ci_above_0": bool(a18["QHNcs_minus_EXPw_joint"]["ci95"][0] > 0),
                             "offgrid_below_half_in_5_of_7": og.get("prereg_A18_1", {}).get("below_half_in_5_of_7")}
        a18["prereg_A18"]["claim_kept"] = bool(a18["prereg_A18"]["QHNcs_beats_EXPw_ci_above_0"]
                                               and a18["prereg_A18"]["offgrid_below_half_in_5_of_7"])
        out["A18_2"] = a18
        print("A18.2", {k: v for k, v in a18.items() if k != "modules"}, flush=True)
    # Progression of the present-bias comparison under successive controls, on one common set of students
    # (paper table): (label, present-biased fit, exponential fit, cost c free?, λ_s free?)
    rows = [("beta-delta vs exponential (v3b)", ("v3b", "QHN"), ("v3b", "EXP"), "fixed", "fixed"),
            ("beta-delta vs exponential with free cost (A11)", ("v3b", "QHN"), ("v3bc", "EXP"), "exp. only", "fixed"),
            ("both with free cost (A12)", ("v3bcq", "QHN"), ("v3bc", "EXP"), "free", "fixed"),
            ("hyperbolic, both with free cost (A13.2)", ("v3bch", "HYP"), ("v3bc", "EXP"), "free", "fixed"),
            ("beta axis extended to 0.05 (A16)", ("v3b_lowbeta", "QHN"), ("v3bc", "EXP"), "exp. only", "fixed"),
            ("both with free cost and submission precision (A17)", ("v3bcsq", "QHN"), ("v3bcs", "EXP"), "free", "free"),
            ("beta-delta vs wide exponential grid (A18.2)", ("v3bcsq", "QHN"), ("v3bcsw", "EXP"), "free, wide", "free"),
            ("hyperbolic, free cost and submission precision (A17.4)", ("v3bcsh", "HYP"), ("v3bcs", "EXP"), "free", "free"),
            ("beta-delta with delta = 1, free cost and submission precision (A17.8)", ("v3bcsq1", "QHN"), ("v3bcs", "EXP"),
             "free", "free")]
    rows = [r for r in rows if path(f"results/fits_{r[1][0]}.parquet").exists() and path(f"results/fits_{r[2][0]}.parquet").exists()]
    fits = {}
    for r in rows:
        for t, m in (r[1], r[2]):
            fits[(t, m)] = load(t, m)
    common = None
    for f in fits.values():
        k = f.select(KEYS + ["days_test"])
        common = k if common is None else common.join(k.drop("days_test"), on=KEYS)
    prog = []
    rng2 = np.random.default_rng([20261109, 52, 2])
    for label, a, b, c_free, ls_free in rows:
        x = common.join(fits[a].drop("days_test"), on=KEYS).join(fits[b].drop("days_test"), on=KEYS, suffix="_b")
        dd = x["days_test"].to_numpy()
        ja, jb = f"eb_ll_test_joint_{a[0]}", f"eb_ll_test_joint_{b[0]}" + ("_b" if a[0] == b[0] else "")
        ea, eb = f"eb_ll_test_effort_{a[0]}", f"eb_ll_test_effort_{b[0]}" + ("_b" if a[0] == b[0] else "")
        prog.append({"label": label, "present_biased": list(a), "exponential": list(b), "cost": c_free,
                     "submission_precision": ls_free,
                     "joint": paired(x[ja].to_numpy(), x[jb].to_numpy(), dd, rng2),
                     "effort": paired(x[ea].to_numpy(), x[eb].to_numpy(), dd, rng2)})
    out["progression"] = {"n_units": common.height, "rows": prog}
    save_json(out, "results/submission_precision.json")
    print({k: v for k, v in out.items() if k not in ("modules", "population")})
