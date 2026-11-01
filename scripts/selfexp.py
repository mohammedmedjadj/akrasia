"""N = 1 analysis: python scripts/selfexp.py [data/self/worklog.csv]. Needs ≥ 2 deadlines logged.
Writes data/self/private/selfexp.json and selfexp.png (gitignored — private by default)."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from akrasia import selfexp  # noqa: E402
from akrasia.config import load_config, path  # noqa: E402

if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else path("data/self/worklog.csv")
    df = selfexp.load_worklog(p)
    wins = selfexp.windows(df)
    if len(wins) < 2:
        sys.exit(f"Only {len(wins)} deadline(s) logged; need at least 2.")
    levels = selfexp.to_levels(wins)
    res = selfexp.fit_self(levels, 13.0, load_config("models"), path("app/priors.npz"))
    out = path("data/self/private")
    out.mkdir(parents=True, exist_ok=True)
    (out / "selfexp.json").write_text(json.dumps(res, indent=2))
    fig, ax = plt.subplots(figsize=(6, 3))
    for w, lv in zip(wins, levels):
        ax.plot(range(-len(lv) + 1, 1), lv, marker="o", ms=3, label=f"{w['task']} {w['deadline']}")
    ax.set_xlabel("days relative to deadline")
    ax.set_ylabel("effort level (0–3)")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(out / "selfexp.png", dpi=150, bbox_inches="tight")
    print(json.dumps(res, indent=1))
