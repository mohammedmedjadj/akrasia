"""Step 33: fit the submission-choice agents (model v3 candidate) to OULAD (prereg A9).

Per module and model (EXP, QHN): joint log-likelihood of effort and submission decisions on the
observed days (A7 truncation; late/missing submissions censored at the deadline day), EB population on
fit windows → posterior predictive held-out log-likelihood of (a) the joint choices and (b) the effort
choices only; full-data population weights for simulation. Resumable per module.
Options: --config/--tag select the variant; --models overrides the config's models; --presentations
restricts the data to some presentations (cross-cohort replication, prereg A13.3).
Outputs: results/fits_<tag>.parquet, results/priors_<tag>.npz (data/cache/fits_<tag>/).
"""
import argparse
import time

import numpy as np
import polars as pl
import yaml

from akrasia.compare import units_for_module
from akrasia.config import path
from akrasia.fit import loglik, n_days
from akrasia.hierarchical import npmle, posterior, posterior_predictive_ll
from akrasia.stopfit import background_levels, count_matrices, loglik_stream, table_stop
from akrasia.weekday import weekday_bias

MODELS = ("EXP", "QHN")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/models_v3.yaml")
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--models", default=None, help="comma-separated, overrides the config")
    ap.add_argument("--presentations", default=None, help="comma-separated code_presentation values to keep")
    ap.add_argument("--stream", action="store_true",
                    help="stream the likelihoods in float32 (grids whose table does not fit in memory; A18.2)")
    args = ap.parse_args()
    cfg3 = yaml.safe_load(path(args.config).read_text())
    if args.models:
        cfg3["models"] = args.models.split(",")
    T, e_max = cfg3["t_max"], cfg3["e_max"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    if args.presentations:
        traj = traj.filter(pl.col("code_presentation").is_in(args.presentations.split(",")))
    rel = pl.col("submission_rel_deadline")
    traj = traj.filter(~(pl.col("submitted") & (rel < 0) & (-rel > pl.col("H") - 1)))   # submitted before window (A7)
    fdir = path(f"data/cache/fits_{args.tag}")
    fdir.mkdir(parents=True, exist_ok=True)
    mods = sorted(traj["code_module"].unique().to_list())
    for mod in mods:
        out = fdir / f"fits_{mod}.parquet"
        if out.exists():
            print(mod, "cached", flush=True)
            continue
        t0 = time.time()
        sub = traj.filter(pl.col("code_module") == mod)
        kappa = float(sub["total_effort"].median())
        t, units = units_for_module(sub)
        bias = weekday_bias(t, T)
        bg = background_levels(t.filter(pl.col("split") == "fit"), T) if cfg3.get("background") else None
        mats = {}
        for s in ("fit", "test"):
            g = t.filter(pl.col("split") == s)
            mats[s] = count_matrices(g["unit"].to_numpy(), g["effort"].to_list(), g["submission_rel_deadline"].to_list(),
                                     g["submitted"].to_list(), g["H"].to_list(), units.height, T, e_max)
        rows, pri = [], {}
        for m in cfg3.get("models", MODELS):
            if args.stream:
                (llf, llt, llt_e), gr = loglik_stream(m, kappa, cfg3, [(mats["fit"][0], "joint"), (mats["test"][0], "joint"),
                                                                       (mats["test"][1], "effort")], bias=bias, background=bg)
            else:
                joint, marg, gr = table_stop(m, kappa, cfg3, bias=bias, background=bg)
                llf = loglik(mats["fit"][0], joint)
                llt = loglik(mats["test"][0], joint)
                del joint                               # free each table as soon as it is used (memory)
                llt_e = loglik(mats["test"][1], marg)
                del marg
            pi_fit, _ = npmle(llf)
            ppj = posterior_predictive_ll(llf, llt, pi_fit)
            ppe = posterior_predictive_ll(llf, llt_e, pi_fit)
            del llt_e
            llfull = np.add(llf, llt, out=llf)          # in place: llf is not used afterwards
            del llf, llt
            pi, _ = npmle(llfull)
            post = posterior(llfull, pi)
            pri[f"{mod}_{m}"] = pi.astype(np.float32)
            cols = {f"eb_{k}": post @ (np.log(gr[k] + 1e-3) if k in ("f", "lam", "h", "lam_s") else gr[k])
                    for k in ("disc", "delta", "f", "lam", "h", "lam_s", "omega", "c")}
            del post, llfull
            rows.append(units.with_columns(model=pl.lit(m), kappa=pl.lit(kappa),
                                           days_test=n_days(mats["test"][1]), days_fit=n_days(mats["fit"][1]),
                                           eb_ll_test_joint=ppj, eb_ll_test_effort=ppe, **cols))
            print(mod, m, f"{time.time() - t0:.0f}s", flush=True)
        pl.concat(rows).write_parquet(out)
        np.savez_compressed(fdir / f"priors_{mod}.npz", **pri)
        if bg is not None:
            np.save(fdir / f"background_{mod}.npy", bg[:7])
    if all((fdir / f"fits_{m}.parquet").exists() for m in mods):
        pl.concat([pl.read_parquet(fdir / f"fits_{m}.parquet") for m in mods]).write_parquet(
            path(f"results/fits_{args.tag}.parquet"), compression="zstd")
        pri = {}
        for m in mods:
            with np.load(fdir / f"priors_{m}.npz") as z:
                pri.update({k: z[k] for k in z.files})
        if cfg3.get("background"):
            pri.update({f"background_{m}": np.load(fdir / f"background_{m}.npy") for m in mods})
        np.savez_compressed(path(f"results/priors_{args.tag}.npz"), **pri)
        print(f"wrote results/fits_{args.tag}.parquet and results/priors_{args.tag}.npz")
