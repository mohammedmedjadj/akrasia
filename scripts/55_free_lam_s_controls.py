"""Step 55: hyperbolic control, cross-cohort replication and equal-parameter form test with a free submission
precision (prereg A17.4, A17.5, A17.8).

A17.4: held-out joint (and effort-only) log-likelihood of QHNcs, EXPcs and HYPcs (naive hyperbolic joint agent,
c and λ_s free, h = 0; results/fits_v3bcsh.parquet), paired bootstrap over students.
A17.5: QHNcs and EXPcs refitted from scratch on the 2013 and on the 2014 presentations separately
(results/fits_v3bcsq_<cohort>.parquet, fits_v3bcs_<cohort>.parquet); QHNcs − EXPcs per cohort (pooled over
modules) and per module-cohort.
A17.8: β-δ with δ = 1 (results/fits_v3bcsq1.parquet; six free parameters like HYPcs and EXPcs) vs EXPcs and HYPcs.
Each part runs when its fits exist.
Output: results/free_lam_s_controls.json.
"""
import json

import numpy as np
import polars as pl

from akrasia.config import path
from akrasia.data import save_json

KEYS = ["code_module", "code_presentation", "id_student"]


def paired(a, b, days, rng, n_boot=2000):
    d = a - b
    idx = (rng.integers(0, d.size, d.size) for _ in range(n_boot))
    boot = np.array([d[i].sum() / days[i].sum() for i in idx])
    return {"diff_ll_per_day": float(d.sum() / days.sum()), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "share_students_first_better": float(np.mean(d > 0)), "n_units": int(d.size)}


def load(tag, model, cols=("eb_ll_test_joint", "eb_ll_test_effort")):
    f = pl.read_parquet(path(f"results/fits_{tag}.parquet")).filter(
        (pl.col("model") == model) & (pl.col("n_windows") >= 2) & (pl.col("days_test") > 0))
    return f.select(KEYS + ["days_test"] + [pl.col(c).alias(f"{c}_{tag}") for c in cols])


if __name__ == "__main__":
    rng = np.random.default_rng([20261109, 55])
    outp = path("results/free_lam_s_controls.json")
    out = json.loads(outp.read_text()) if outp.exists() else {}
    if path("results/fits_v3bcsh.parquet").exists():
        q, e, h = load("v3bcsq", "QHN"), load("v3bcs", "EXP"), load("v3bcsh", "HYP")
        j = q.join(e.drop("days_test"), on=KEYS).join(h.drop("days_test"), on=KEYS)
        days = j["days_test"].to_numpy()
        col = lambda c: j[c].to_numpy()
        a = {"joint_per_day": {m: float(col(f"eb_ll_test_joint_{t}").sum() / days.sum())
                               for m, t in (("QHNcs", "v3bcsq"), ("EXPcs", "v3bcs"), ("HYPcs", "v3bcsh"))}}
        for name, (x, y) in {"HYPcs_minus_EXPcs": ("v3bcsh", "v3bcs"), "QHNcs_minus_HYPcs": ("v3bcsq", "v3bcsh")}.items():
            for part in ("joint", "effort"):
                a[f"{name}_{part}"] = paired(col(f"eb_ll_test_{part}_{x}"), col(f"eb_ll_test_{part}_{y}"), days, rng)
        a["modules_QHNcs_minus_HYPcs_joint"] = {}
        for mod in sorted(j["code_module"].unique().to_list()):
            m = (j["code_module"] == mod).to_numpy()
            a["modules_QHNcs_minus_HYPcs_joint"][mod] = paired(col("eb_ll_test_joint_v3bcsq")[m],
                                                               col("eb_ll_test_joint_v3bcsh")[m], days[m], rng)
        a["prediction_HYPcs_beats_EXPcs"] = a["HYPcs_minus_EXPcs_joint"]["ci95"][0] > 0
        d = a["QHNcs_minus_HYPcs_joint"]
        a["form"] = ("beta-delta" if d["ci95"][0] > 0 else "hyperbolic" if d["ci95"][1] < 0 else "undetermined")
        out["A17_4"] = a
        print({k: v for k, v in a.items() if not k.startswith("modules")}, flush=True)
    if path("results/fits_v3bcsq1.parquet").exists() and path("results/fits_v3bcsh.parquet").exists():   # A17.8
        q1, e, h = load("v3bcsq1", "QHN"), load("v3bcs", "EXP"), load("v3bcsh", "HYP")
        j = q1.join(e.drop("days_test"), on=KEYS).join(h.drop("days_test"), on=KEYS)
        days = j["days_test"].to_numpy()
        col = lambda c: j[c].to_numpy()
        a = {}
        for name, (x, y) in {"QHN1cs_minus_EXPcs": ("v3bcsq1", "v3bcs"), "QHN1cs_minus_HYPcs": ("v3bcsq1", "v3bcsh")}.items():
            for part in ("joint", "effort"):
                a[f"{name}_{part}"] = paired(col(f"eb_ll_test_{part}_{x}"), col(f"eb_ll_test_{part}_{y}"), days, rng)
        a["modules_QHN1cs_minus_HYPcs_joint"] = {}
        for mod in sorted(j["code_module"].unique().to_list()):
            m = (j["code_module"] == mod).to_numpy()
            a["modules_QHN1cs_minus_HYPcs_joint"][mod] = paired(col("eb_ll_test_joint_v3bcsq1")[m],
                                                                col("eb_ll_test_joint_v3bcsh")[m], days[m], rng)
        a["prediction_QHN1cs_beats_EXPcs"] = a["QHN1cs_minus_EXPcs_joint"]["ci95"][0] > 0
        d = a["QHN1cs_minus_HYPcs_joint"]
        a["form"] = ("beta-delta" if d["ci95"][0] > 0 else "hyperbolic" if d["ci95"][1] < 0 else "undetermined")
        out["A17_8"] = a
        print({k: v for k, v in a.items() if not k.startswith("modules")}, flush=True)
    cohorts = ("2013", "2014")
    if all(path(f"results/fits_{t}_{c}.parquet").exists() for t in ("v3bcsq", "v3bcs") for c in cohorts):
        per = {}
        for coh in cohorts:
            qq = load(f"v3bcsq_{coh}", "QHN", ("eb_ll_test_joint",))
            ee = load(f"v3bcs_{coh}", "EXP", ("eb_ll_test_joint",))
            jj = qq.join(ee.drop("days_test"), on=KEYS)
            dd = jj["days_test"].to_numpy()
            x, y = jj[f"eb_ll_test_joint_v3bcsq_{coh}"].to_numpy(), jj[f"eb_ll_test_joint_v3bcs_{coh}"].to_numpy()
            res = {"pooled": paired(x, y, dd, rng), "modules": {}}
            for mod in sorted(jj["code_module"].unique().to_list()):
                m = (jj["code_module"] == mod).to_numpy()
                res["modules"][mod] = paired(x[m], y[m], dd[m], rng)
            per[coh] = res
            print(coh, res["pooled"], {k: round(1000 * v["diff_ll_per_day"], 1) for k, v in res["modules"].items()}, flush=True)
        mc = [v for c in per.values() for v in c["modules"].values()]
        out["A17_5"] = {"cohorts": per, "n_module_cohorts": len(mc),
                        "n_module_cohorts_positive": sum(v["diff_ll_per_day"] > 0 for v in mc),
                        "n_module_cohorts_ci_above_0": sum(v["ci95"][0] > 0 for v in mc),
                        "prediction_both_cohorts_ci_above_0": all(per[c]["pooled"]["ci95"][0] > 0 for c in per)}
        out["A17_5"]["prediction_ge_10_of_13_positive"] = out["A17_5"]["n_module_cohorts_positive"] >= 10
        print({k: v for k, v in out["A17_5"].items() if k != "cohorts"})
    save_json(out, "results/free_lam_s_controls.json")
