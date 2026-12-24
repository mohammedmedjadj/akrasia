"""Which procrastinator are you? — Streamlit demo (CLAUDE.md §8.1).

Run: uv sync --extra app && uv run streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akrasia import demo
from akrasia.config import load_config

st.set_page_config(page_title="Which procrastinator are you?", layout="centered")
st.title("Which procrastinator are you?")
st.write(
    "Think of one past deadline (an essay, a problem set, an exam). For each day before it, rate how much "
    "you worked: **0** = nothing, **1** = a little, **2** = a fair amount, **3** = a lot. "
    "The last number is the deadline day itself."
)
st.warning(
    "One trajectory gives a rough estimate, not a diagnosis. The models were calibrated on UK distance-learning "
    "students (OULAD, 2013–2014). Interim-deadline numbers are simulations, not evidence about what works for people."
)

cfg = load_config("models")
KAPPA = 13.0  # median total window effort of the reference module (DDD), see demo.REFERENCE_MODULE
example = "0,0,0,1,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,2,0,0,0,1,0,0,2,0,1,2,3,3,2,3,1"
txt = st.text_input("Your daily effort, oldest day first (14 to 35 numbers between 0 and 3)", example)
try:
    levels = [int(x) for x in txt.replace(" ", "").split(",") if x != ""]
    ok = 14 <= len(levels) <= 35 and all(0 <= x <= 3 for x in levels)
except ValueError:
    ok = False
if not ok:
    st.error("Please enter 14 to 35 integers between 0 and 3, separated by commas.")
    st.stop()
sub_txt = st.text_input("How many days before the deadline did you hand the work in? "
                        "(0 = on the deadline day; leave empty if late or never)", "1")
try:
    submit_days_before = None if sub_txt.strip() == "" else int(sub_txt)
    ok_sub = submit_days_before is None or 0 <= submit_days_before < len(levels)
except ValueError:
    ok_sub = False
if not ok_sub:
    st.error("Please enter a whole number of days between 0 and the number of days entered, or leave it empty.")
    st.stop()


@st.cache_data(show_spinner="Fitting the effort-and-submission model…")
def run_joint(levels, submit_days_before):
    import yaml
    cfg = lambda f: yaml.safe_load((ROOT / "configs" / f).read_text())
    specs = {"EXP": (cfg("models_v3bcs.yaml"), ROOT / "results" / "priors_v3bcs.npz"),       # free cost and
             "QHN": (cfg("models_v3bcs_qhn.yaml"), ROOT / "results" / "priors_v3bcsq.npz")}  # submission precision
    return demo.analyse_joint(list(levels), submit_days_before, KAPPA, specs["QHN"][0], specs["QHN"][1], specs=specs)


joint = run_joint(tuple(levels), submit_days_before)
if joint is not None:
    st.subheader("Your result")
    q = joint["models"]["QHN"]
    st.metric("Chance that the present-biased model explains these days better than the steady one",
              f"{100 * joint['p_present_bias']:.0f} %")
    st.write(f"Estimated present bias: β ≈ {q['post_mean_disc']:.2f} (± {q['post_sd_disc']:.2f}). A value of 1 means no "
             f"bias; lower values mean that today counts more than any other day. About "
             f"{100 * q['post_mean_omega']:.0f} % of your activity looks like background study, not work for this deadline.")
    st.caption("This uses both your daily effort and the day you handed in. With a single assignment the estimate is very "
               "rough: 50 % means that the two models cannot be told apart.")


@st.cache_data(show_spinner="Fitting the four models…")
def run(levels):
    return demo.analyse(list(levels), KAPPA, cfg, ROOT / "app" / "priors.npz")


if st.toggle("Show more: effort only, and simulated deadlines (takes about half a minute)"):
    st.write("These models ignore the hand-in day. The paper shows that effort alone cannot tell the types of student "
             "apart, so read the 'closest model' as an illustration. It can disagree with the result above.")
    res = run(tuple(levels))
    best = res["best_model"]
    names = {"EXP": "Exponential (steady)", "HYP": "Hyperbolic", "QHN": "Naive present-biased (β-δ)",
             "QHS": "Sophisticated present-biased (β-δ)"}
    st.subheader(f"Closest model: {names[best]}")
    s = res["models"][best]
    st.write(demo.profile_text(best, s))
    st.caption("How well each model explains your trajectory (posterior probability, equal prior on models):")
    st.bar_chart({names[m]: 100 * v["model_prob"] for m, v in res["models"].items()}, horizontal=True,
                 x_label="probability (%)")

    theta = {"disc": s["post_mean_disc"], "f": s["post_mean_f"], "lam": float(np.exp(s["post_mean_log_lam"])),
             "delta": s.get("post_mean_delta", 1.0)}
    curve = demo.expected_curve(best, theta, levels, KAPPA, cfg)
    st.line_chart({"you": levels, "model (expected)": curve.tolist()})

    st.subheader("Would interim deadlines help a simulated student like you?")
    benefit = demo.deadline_benefit(best, theta, KAPPA, cfg)
    cols = st.columns(3)
    base = benefit["1 deadline"]
    for col, (k, v) in zip(cols, benefit.items()):
        col.metric(k, f"{100 * v:.0f} %", None if k == "1 deadline" else f"{100 * (v - base):+.0f} pts")
    st.caption("Probability of reaching 80 % of the reward in a 35-day task, simulated for an agent with your "
               "estimated parameters. Same total work and reward in every schedule.")

    st.subheader("Best deadline schedule for this simulated student")
    sched = demo.optimal_schedule(best, theta["disc"], ROOT / "results" / "optimal_schedules.csv")
    if sched is None:
        st.write("Run `make simulate` to build the schedule table.")
    elif not sched["interim_days"]:
        st.write("For the closest simulated profile, adding interim deadlines did not raise completion: "
                 "one final deadline was best.")
    else:
        st.write(f"For the closest simulated profile, the best schedule for a 35-day task adds interim deadlines on "
                 f"day(s) **{', '.join(map(str, sched['interim_days']))}** "
                 f"(completion {100 * sched['completion_best']:.0f} % vs {100 * sched['completion_single']:.0f} % "
                 f"with one deadline).")
    st.caption("Simulated students only: this is not evidence about what works for people.")
