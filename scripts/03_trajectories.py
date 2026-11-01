"""Step 3: build (student, assessment-window) effort trajectories (CLAUDE.md §5).

Writes data/processed/trajectories.parquet, results/trajectory_counts.json, results/effort_cutoffs.json.
"""
import time

from akrasia.config import load_config, path
from akrasia.data import save_json
from akrasia.effort import build_trajectories

if __name__ == "__main__":
    t0 = time.time()
    cfg = load_config("data")
    traj, counts, cutoffs = build_trajectories(cfg)
    out = path("data/processed/trajectories.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    traj.write_parquet(out, compression="zstd")
    counts["parquet_bytes"] = out.stat().st_size
    save_json(counts, "results/trajectory_counts.json")
    save_json({m: {"q1": q[0], "q2": q[1]} for m, q in cutoffs.items()}, "results/effort_cutoffs.json")
    for k, v in counts.items():
        print(f"{k}: {v}")
    print(f"done in {time.time() - t0:.0f}s")
