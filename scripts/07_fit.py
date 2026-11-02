"""Step 7: fit the agents to every student-presentation (CLAUDE.md §6.6; model v2, prereg A4).

Variants (pre-registered ablations, A4):
  main    — v2: all four agents, weekday bias, grid MLE + empirical Bayes (primary)
  nobias  — same without the weekday bias (H6)
  delta1  — QHN and QHS with δ fixed at 1, with the weekday bias (H7)
  urg     — fifth competitor URG (urgency without discounting, prereg A6), with the weekday bias
  subtrunc — all five agents, days after an early submission removed (robustness, prereg A7)

Resumable: one parquet per module in data/cache/fits_<variant>/. Outputs results/fits.parquet
(main) or results/fits_<variant>.parquet; main also writes app/priors.npz and caches full-data
log-likelihood matrices in data/cache/ll/ (for the NumPyro hierarchical model).

Usage: python scripts/07_fit.py [--variant main|nobias|delta1] [MODULE ...]
"""
import argparse
import copy
import time

import numpy as np
import polars as pl

from akrasia.compare import fit_module, units_for_module
from akrasia.config import load_config, path
from akrasia.weekday import weekday_bias

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="main", choices=["main", "nobias", "delta1", "urg", "subtrunc"])
    ap.add_argument("modules", nargs="*")
    args = ap.parse_args()
    cfg = load_config("models")
    models = cfg["models"]
    use_bias = cfg.get("weekday_bias", False)
    if args.variant == "nobias":
        use_bias = False
    if args.variant == "urg":               # fifth competitor (prereg A6)
        models = ["URG"]
    if args.variant == "subtrunc":          # submission-aware robustness (prereg A7)
        models = list(cfg["models"]) + ["URG"]
    if args.variant == "delta1":
        cfg = copy.deepcopy(cfg)
        cfg["grid"].pop("qh_delta")
        models = ["QHN", "QHS"]
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    if args.variant == "subtrunc":
        # days after an early submission are not choices about this assessment (A7)
        rel = pl.col("submission_rel_deadline")
        early = pl.col("submitted") & (rel < 0)
        n0 = traj.height
        traj = traj.filter(~(early & (-rel > pl.col("H") - 1)))           # submitted before the window
        traj = traj.with_columns(min_tau=pl.when(early).then(-rel).otherwise(0).cast(pl.Int64))
        print(f"subtrunc: dropped {n0 - traj.height} pairs submitted before their window; "
              f"{int((traj['min_tau'] > 0).sum())} pairs truncated", flush=True)
    all_mods = sorted(traj["code_module"].unique().to_list())
    modules = args.modules or all_mods
    suffix = "" if args.variant == "main" else f"_{args.variant}"
    fdir, ldir = path(f"data/cache/fits{suffix}"), path("data/cache/ll")
    fdir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    for m in modules:
        out = fdir / f"fits_{m}.parquet"
        if out.exists():
            print(m, "cached", flush=True)
            continue
        t0 = time.time()
        sub = traj.filter(pl.col("code_module") == m)
        kappa = float(sub["total_effort"].median())
        bias = weekday_bias(units_for_module(sub.drop("min_tau", strict=False))[0], cfg["t_max"]) if use_bias else None
        priors = {}
        fits = fit_module(sub, kappa, cfg, models=models, cache_dir=ldir if args.variant == "main" else None,
                          module=m, bias=bias, priors=priors)
        fits = fits.with_columns(weekday_bias=pl.lit(use_bias))
        fits.write_parquet(out)
        if args.variant in ("main", "urg"):
            np.savez_compressed(fdir / f"priors_{m}.npz", **priors)
        if args.variant == "main":
            if bias is not None:
                np.save(fdir / f"weekday_bias_{m}.npy", bias[:7])
        print(m, fits.height // len(models), "units", f"{time.time() - t0:.0f}s", flush=True)
    if all((fdir / f"fits_{m}.parquet").exists() for m in all_mods):
        fits = pl.concat([pl.read_parquet(fdir / f"fits_{m}.parquet") for m in all_mods])
        fits.write_parquet(path(f"results/fits{suffix}.parquet"), compression="zstd")
        print(f"wrote results/fits{suffix}.parquet", fits.height)
        if args.variant == "urg":            # add URG population weights to the demo/PPC priors
            pri = dict(np.load(path("app/priors.npz"))) if path("app/priors.npz").exists() else {}
            for m in all_mods:
                with np.load(fdir / f"priors_{m}.npz") as z:
                    pri.update({k: z[k] for k in z.files})
            np.savez_compressed(path("app/priors.npz"), **pri)
        if args.variant == "main":
            pri = {}
            for m in all_mods:
                with np.load(fdir / f"priors_{m}.npz") as z:
                    pri.update({k: z[k] for k in z.files})
            path("app").mkdir(exist_ok=True)
            np.savez_compressed(path("app/priors.npz"), **pri)
            wb = {m: np.load(fdir / f"weekday_bias_{m}.npy").tolist() for m in all_mods
                  if (fdir / f"weekday_bias_{m}.npy").exists()}
            import json
            path("results/weekday_bias.json").write_text(json.dumps(wb, indent=1) + "\n")
