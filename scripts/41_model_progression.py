"""Step 41: summary figure of the model progression (v2 effort-only → v3 joint → v3b with background).

Reads existing results only: held-out effort log-likelihood per day on identical days (v2 subtrunc, v3,
v3b; EXP), median total-variation distance of simulated vs observed submission timing (v2 populations
with a submission rule, DDD best case; v3; v3b), and the share of population mass that would never find
working worth its start cost (module range). Output: results/model_progression.json,
figures/fig14_model_progression.{pdf,png}.
"""
import json

from akrasia import plots
from akrasia.config import path
from akrasia.data import save_json


def j(name):
    return json.loads(path(f"results/{name}").read_text())


if __name__ == "__main__":
    v3, v3b, se, mc = j("v3_summary.json"), j("v3b_summary.json"), j("submission_explore.json"), j("exp4_mechanism.json")
    out = {
        "labels": ["effort only (v2)", "effort + submission (v3)", "+ background (v3b)"],
        "effort_ll_per_day_EXP": [v3["effort_heldout"]["EXP"]["v2_subtrunc"], v3["effort_heldout"]["EXP"]["v3"],
                                  v3b["effort_heldout"]["EXP"]["v3"]],
        "timing_tv": [se["best_run"]["total_variation_vs_observed"], v3["tv_EXP_median"], v3b["tv_EXP_median"]],
        "timing_tv_note": "v2: best of 24 submission rules on DDD; v3/v3b: median over modules",
        "never_worth_working_range": [
            [min(mc["share_never_worth_working"]["EXP"].values()), max(mc["share_never_worth_working"]["EXP"].values())],
            [min(v3["regime_never_worth_working"]["EXP"].values()), max(v3["regime_never_worth_working"]["EXP"].values())],
            [min(v3b["regime_never_worth_working"]["EXP"].values()), max(v3b["regime_never_worth_working"]["EXP"].values())]],
    }
    save_json(out, "results/model_progression.json")
    plots.fig14_model_progression(out, path("figures"))
    print(out)
