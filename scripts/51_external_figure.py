"""Step 51: figure of the external test (reads results/hb_main.json and results/hb_supp.json)."""
import json

from akrasia import plots
from akrasia.config import path

if __name__ == "__main__":
    # the wide-grid runs (A18.3) are the primary external result when they exist
    suf = "_wide" if all(path(f"results/hb_{s}_wide.json").exists() for s in ("main", "supp")) else ""
    res = {s: json.loads(path(f"results/hb_{s}{suf}.json").read_text()) for s in ("main", "supp")
           if path(f"results/hb_{s}{suf}.json").exists()}
    plots.fig16_external(res, path("figures"))
