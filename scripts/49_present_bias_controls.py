"""Step 49: hyperbolic control and cross-cohort replication of the v3b present-bias signal (prereg A13.2–3).

A13.2: held-out joint (and effort-only) log-likelihood of QHN (v3b), EXPc and HYPc (naive hyperbolic with
submission choice, background and free cost; results/fits_v3bch.parquet), paired bootstrap over students.
A13.3: QHN (v3b grid) and EXPc refitted from scratch on the 2013 and on the 2014 presentations separately
(results/fits_v3b_<cohort>.parquet, fits_v3bc_<cohort>.parquet); QHN − EXPc per cohort (pooled over
modules) and per module-cohort.
Output: results/present_bias_controls.json.
"""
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
    rng = np.random.default_rng([20261109, 49])
    out = {}
    q, e, h = load("v3b", "QHN"), load("v3bc", "EXP"), load("v3bch", "HYP")
    j = q.join(e.drop("days_test"), on=KEYS).join(h.drop("days_test"), on=KEYS)
    days = j["days_test"].to_numpy()
    col = lambda c: j[c].to_numpy()
    out["A13_2"] = {
        "joint_per_day": {m: float(col(f"eb_ll_test_joint_{t}").sum() / days.sum())
                          for m, t in (("QHN", "v3b"), ("EXPc", "v3bc"), ("HYPc", "v3bch"))},
        "HYPc_minus_EXPc_joint": paired(col("eb_ll_test_joint_v3bch"), col("eb_ll_test_joint_v3bc"), days, rng),
        "QHN_minus_HYPc_joint": paired(col("eb_ll_test_joint_v3b"), col("eb_ll_test_joint_v3bch"), days, rng),
        "HYPc_minus_EXPc_effort": paired(col("eb_ll_test_effort_v3bch"), col("eb_ll_test_effort_v3bc"), days, rng),
        "QHN_minus_HYPc_effort": paired(col("eb_ll_test_effort_v3b"), col("eb_ll_test_effort_v3bch"), days, rng),
    }
    if path("results/fits_v3bcq.parquet").exists():          # β-δ with a free cost (A12) vs HYPc: equal footing
        qc = load("v3bcq", "QHN")
        jq = qc.join(h.drop("days_test"), on=KEYS)
        dq = jq["days_test"].to_numpy()
        out["A13_2"]["QHNc_minus_HYPc_joint"] = paired(jq["eb_ll_test_joint_v3bcq"].to_numpy(),
                                                        jq["eb_ll_test_joint_v3bch"].to_numpy(), dq, rng)
    out["A13_2"]["prediction_HYPc_beats_EXPc"] = out["A13_2"]["HYPc_minus_EXPc_joint"]["ci95"][0] > 0
    d = out["A13_2"]["QHN_minus_HYPc_joint"]
    out["A13_2"]["claim"] = ("beta-delta specifically (QHN > HYPc)" if d["ci95"][0] > 0 else
                             "decreasing impatience (HYPc >= QHN)")
    print(out["A13_2"], flush=True)
    # A13.3 cross-cohort replication
    per = {}
    if not all(path(f"results/fits_{t}_{c}.parquet").exists() for t in ("v3b", "v3bc") for c in ("2013", "2014")):
        save_json(out, "results/present_bias_controls.json")
        raise SystemExit("cohort fits not available yet")
    for coh in ("2013", "2014"):
        qq, ee = load(f"v3b_{coh}", "QHN", ("eb_ll_test_joint",)), load(f"v3bc_{coh}", "EXP", ("eb_ll_test_joint",))
        jj = qq.join(ee.drop("days_test"), on=KEYS)
        dd = jj["days_test"].to_numpy()
        a, b = jj[f"eb_ll_test_joint_v3b_{coh}"].to_numpy(), jj[f"eb_ll_test_joint_v3bc_{coh}"].to_numpy()
        res = {"pooled": paired(a, b, dd, rng), "modules": {}}
        for mod in sorted(jj["code_module"].unique().to_list()):
            m = (jj["code_module"] == mod).to_numpy()
            res["modules"][mod] = paired(a[m], b[m], dd[m], rng)
        per[coh] = res
        print(coh, res["pooled"], {k: round(1000 * v["diff_ll_per_day"], 1) for k, v in res["modules"].items()}, flush=True)
    mc = [v for c in per.values() for v in c["modules"].values()]
    out["A13_3"] = {"cohorts": per, "n_module_cohorts": len(mc),
                    "n_module_cohorts_positive": sum(v["diff_ll_per_day"] > 0 for v in mc),
                    "n_module_cohorts_ci_above_0": sum(v["ci95"][0] > 0 for v in mc)}
    out["A13_3"]["prediction_both_cohorts_ci_above_0"] = all(per[c]["pooled"]["ci95"][0] > 0 for c in per)
    out["A13_3"]["prediction_ge_10_of_13_positive"] = out["A13_3"]["n_module_cohorts_positive"] >= 10
    save_json(out, "results/present_bias_controls.json")
    print({k: v for k, v in out["A13_3"].items() if k != "cohorts"})
