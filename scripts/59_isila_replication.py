"""Step 59: independent descriptive replication of the rush to submission (prereg A19).

Data: ISILA piloting curated xAPI dataset (López-Pernas et al., Zenodo, DOI 10.5281/zenodo.18793674, CC BY 4.0),
downloaded into data/raw/isila/ (gitignored) and verified by md5. Only the CSV is read; no agent is fitted (the
dataset has no deadlines). Unit: a (learner, course, UTC day) with at least one "submitted" event. Activity on a
day: the learner's events in that course that day, excluding the verbs "submitted", "attained grade for" and
"received" and every event on an object the learner submitted on the submission day. Mean activity on days −5 … +3
around the submission day, bootstrap over learners. Output: results/isila_replication.json.
"""
import hashlib
import urllib.request

import numpy as np
import polars as pl

from akrasia.config import path
from akrasia.data import save_json

URL = "https://zenodo.org/api/records/18793674/files/isila_all.csv/content"
MD5 = "f1e7196930dd2fac3493d6ce286a7964"
EXCLUDED_VERBS = ["submitted", "attained grade for", "received"]
DAYS = list(range(-5, 4))
N_BOOT = 2000


def download():
    dest = path("data/raw/isila/isila_all.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or hashlib.md5(dest.read_bytes()).hexdigest() != MD5:
        urllib.request.urlretrieve(URL, dest)
    assert hashlib.md5(dest.read_bytes()).hexdigest() == MD5, "checksum mismatch"
    return dest


def profile(d: pl.DataFrame, isolated: bool = False):
    """Rows: one per submission day, columns: activity on DAYS. Returns (matrix [n, 9], learner ids, universities)."""
    keys = ["actor.id", "Course"]
    sub = d.filter(pl.col("verb.display") == "submitted")
    sub_days = sub.select(keys + ["day", "University"]).unique(subset=keys + ["day"])
    if isolated:
        s = sub_days.sort(keys + ["day"]).with_columns(
            prev=(pl.col("day") - pl.col("day").shift(1).over(keys)).dt.total_days(),
            nxt=(pl.col("day").shift(-1).over(keys) - pl.col("day")).dt.total_days())
        sub_days = s.filter((pl.col("prev").is_null() | (pl.col("prev") > 3)) & (pl.col("nxt").is_null() | (pl.col("nxt") > 3))
                            ).drop("prev", "nxt")
    # events to count: not the excluded verbs, and not on an object the learner submitted on that submission day
    act = d.filter(~pl.col("verb.display").is_in(EXCLUDED_VERBS))
    subobj = sub.select(keys + ["day", "object.definition.name"]).unique().rename({"day": "sub_day"})
    j = sub_days.rename({"day": "sub_day"}).join(act.select(keys + ["day", "object.definition.name"]), on=keys, how="left")
    j = j.with_columns(rel=(pl.col("day") - pl.col("sub_day")).dt.total_days()).filter(pl.col("rel").is_between(-5, 3))
    j = j.join(subobj.with_columns(own=pl.lit(True)), on=keys + ["sub_day", "object.definition.name"], how="left",
               nulls_equal=False).filter(pl.col("own").is_null())
    cnt = j.group_by(keys + ["sub_day", "rel"]).len()
    base = sub_days.rename({"day": "sub_day"}).sort(keys + ["sub_day"]).with_row_index("row")
    cnt = cnt.join(base.select(keys + ["sub_day", "row"]), on=keys + ["sub_day"])
    M = np.zeros((base.height, len(DAYS)))
    M[cnt["row"].to_numpy(), cnt["rel"].to_numpy() + 5] = cnt["len"].to_numpy()
    return M, base["actor.id"].to_numpy(), base["University"].to_numpy()


def summarise(M, learners, rng):
    """Mean profile and bootstrap (over learners) CIs of day 0 − day −1 and day 0 − day +1."""
    ids, inv = np.unique(learners, return_inverse=True)
    sums = np.zeros((ids.size, M.shape[1]))
    np.add.at(sums, inv, M)
    n = np.bincount(inv, minlength=ids.size).astype(float)
    mean = sums.sum(0) / n.sum()
    boot = np.empty((N_BOOT, 2))
    for b in range(N_BOOT):
        i = rng.integers(0, ids.size, ids.size)
        m = sums[i].sum(0) / n[i].sum()
        boot[b] = m[5] - m[4], m[5] - m[6]
    out = {"n_submission_days": int(M.shape[0]), "n_learners": int(ids.size),
           "mean_activity": dict(zip(map(str, DAYS), mean.tolist()))}
    for k, name in enumerate(("day0_minus_day_before", "day0_minus_day_after")):
        out[name] = {"diff": float((mean[5] - mean[4], mean[5] - mean[6])[k]),
                     "ci95": np.percentile(boot[:, k], [2.5, 97.5]).tolist()}
    return out


if __name__ == "__main__":
    rng = np.random.default_rng([20261114, 59])
    d = pl.read_csv(download(), infer_schema_length=20000).with_columns(
        day=pl.col("timestamp").str.to_datetime(time_zone="UTC", strict=False).dt.date()).filter(pl.col("day").is_not_null())
    out = {"dataset": "ISILA piloting curated xAPI dataset, DOI 10.5281/zenodo.18793674 (CC BY 4.0)",
           "n_events": d.height, "n_learners": d["actor.id"].n_unique(), "n_courses": d["Course"].n_unique(),
           "n_universities": d["University"].n_unique(), "excluded_verbs": EXCLUDED_VERBS}
    M, learners, uni = profile(d)
    out["pooled"] = summarise(M, learners, rng)
    out["universities"] = {u: summarise(M[uni == u], learners[uni == u], rng) for u in sorted(set(uni))
                           if int((uni == u).sum()) >= 30}
    out["universities_below_30_submission_days"] = sorted(u for u in set(uni) if int((uni == u).sum()) < 30)
    Mi, li, _ = profile(d, isolated=True)
    out["robustness_isolated_submission_days"] = summarise(Mi, li, rng)
    Mv, lv, _ = profile(d.filter(pl.col("verb.display").is_in(["viewed", "submitted"])))
    out["robustness_viewed_events_only"] = summarise(Mv, lv, rng)
    p = out["pooled"]
    us = out["universities"]
    same = sum(v["day0_minus_day_before"]["diff"] > 0 and v["day0_minus_day_after"]["diff"] > 0 for v in us.values())
    need = min(4, len(us))
    out["prereg_A19"] = {"A19_1_peak_on_submission_day": bool(p["day0_minus_day_before"]["ci95"][0] > 0
                                                              and p["day0_minus_day_after"]["ci95"][0] > 0),
                         "n_universities_qualifying": len(us), "n_universities_same_sign": same,
                         "A19_2_universities": bool(len(us) > 0 and same >= need)}
    save_json(out, "results/isila_replication.json")
    print({k: v for k, v in out.items() if k not in ("universities",)})
    print({u: (v["n_submission_days"], round(v["day0_minus_day_before"]["diff"], 2), round(v["day0_minus_day_after"]["diff"], 2))
           for u, v in us.items()})
