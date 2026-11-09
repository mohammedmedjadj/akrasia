"""Step 51: figure of the external test (reads results/hb_main.json and results/hb_supp.json)."""
import json

from akrasia import plots
from akrasia.config import path

if __name__ == "__main__":
    res = {s: json.loads(path(f"results/hb_{s}.json").read_text()) for s in ("main", "supp")
           if path(f"results/hb_{s}.json").exists()}
    plots.fig16_external(res, path("figures"))
