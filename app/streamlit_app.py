"""Which procrastinator are you? Streamlit demo.

The page itself (drawing, comparison with real students, charts) is app/effort_picker/index.html. Python only runs the
two simulated students of the paper on the days that were drawn.
Run: uv sync --extra app && uv run streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from akrasia import demo

KAPPA = 13.0  # median total window effort of the reference module (DDD), see demo.REFERENCE_MODULE

st.set_page_config(page_title="Which procrastinator are you?", layout="centered")
st.markdown("<style>.block-container{padding:4.5rem 1rem 2rem;max-width:800px} header{display:none} "
            "[data-stale=true]{opacity:1!important}</style>", unsafe_allow_html=True)

picker = components.declare_component("effort_picker", path=str(ROOT / "app" / "effort_picker"))


@st.cache_data
def reference() -> dict:
    return json.loads((ROOT / "results" / "demo_reference.json").read_text())


@st.cache_data(show_spinner=False, max_entries=500)
def run_joint(levels: tuple, submit_days_before: int | None) -> dict:
    def cfg(name):
        return yaml.safe_load((ROOT / "configs" / name).read_text())
    specs = {"EXP": (cfg("models_v3bcs.yaml"), ROOT / "results" / "priors_v3bcs.npz"),       # free cost and
             "QHN": (cfg("models_v3bcs_qhn.yaml"), ROOT / "results" / "priors_v3bcsq.npz")}  # hand-in precision
    r = demo.analyse_joint(list(levels), submit_days_before, KAPPA, *specs["QHN"], specs=specs)
    q = r["models"]["QHN"]
    return {"p": r["p_present_bias"], "beta": q["post_mean_disc"], "sd": q["post_sd_disc"]}


def valid(v) -> bool:
    """The browser sends the drawing: check it before computing anything."""
    if not isinstance(v, dict) or not isinstance(v.get("levels"), list):
        return False
    lv, s = v["levels"], v.get("submit")
    return (len(lv) in (14, 21, 28, 35) and all(type(x) is int and 0 <= x <= 3 for x in lv) and sum(lv) > 0
            and (s is None or (type(s) is int and 0 <= s < len(lv))) and isinstance(v.get("id"), str))


result = st.session_state.get("result")
value = picker(reference=reference(), result=result, key="picker", default=None)
if valid(value) and value["id"] != (result or {}).get("id"):
    st.session_state["result"] = {"id": value["id"], **run_joint(tuple(value["levels"]), value["submit"])}
    st.rerun()
