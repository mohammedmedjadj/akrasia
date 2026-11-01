"""Step 7: fit the four agents to every student-presentation (CLAUDE.md §6.6).

Resumable: one parquet per module in data/cache/fits/ (skipped if present). Full-data
log-likelihood matrices are cached in data/cache/ll/ for the hierarchical model and the demo.
Final output: results/fits.parquet (one row per unit × model; parameters + log-likelihoods).

Usage: python scripts/07_fit.py [MODULE ...]
"""
import sys
import time

import polars as pl

from akrasia.compare import fit_module
from akrasia.config import load_config, path

if __name__ == "__main__":
    cfg = load_config("models")
    traj = pl.read_parquet(path("data/processed/trajectories.parquet"))
    modules = sys.argv[1:] or sorted(traj["code_module"].unique().to_list())
    fdir, ldir = path("data/cache/fits"), path("data/cache/ll")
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
        fits = fit_module(sub, kappa, cfg, cache_dir=ldir, module=m)
        fits.write_parquet(out)
        print(m, fits.height // 4, "units", f"{time.time() - t0:.0f}s", flush=True)
    all_mods = sorted(traj["code_module"].unique().to_list())
    if all((fdir / f"fits_{m}.parquet").exists() for m in all_mods):
        fits = pl.concat([pl.read_parquet(fdir / f"fits_{m}.parquet") for m in all_mods])
        fits.write_parquet(path("results/fits.parquet"), compression="zstd")
        print("wrote results/fits.parquet", fits.height)
