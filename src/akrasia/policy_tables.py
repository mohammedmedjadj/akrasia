"""Parameter grids and precomputed policy tables (CLAUDE.md §6.4).

Grid axes (flattened in this order, λ fastest): disc (δ for EXP, k for HYP, β for QHN/QHS), c
(quadratic cost, fixed), f (fixed cost of starting), qh_delta (long-run daily factor δ of the β-δ
models; a single value 1.0 for EXP/HYP and in v1) and λ (inverse temperature).
"""
from __future__ import annotations

import numpy as np

from akrasia.agents import (
    DISC_NAME,
    _log_softmax,
    bias_logits,
    log_policy,
    naive_q,
    reward_saturating,
    urgency,
)

PARAMS = ("disc", "c", "f", "delta", "lam")


def axis_values(spec: dict) -> np.ndarray:
    if spec["kind"] == "values":                       # explicit list of grid values
        return np.asarray(spec["values"], dtype=np.float64)
    kind, lo, hi, n = spec["kind"], spec["lo"], spec["hi"], spec["n"]
    if kind == "lin":
        v = np.linspace(lo, hi, n)
    elif kind == "geom":
        v = np.geomspace(lo, hi, n)
    elif kind == "one_minus_geom":
        v = np.sort(1.0 - np.geomspace(lo, hi, n))
    else:
        raise ValueError(kind)
    if spec.get("include_one"):
        v = np.append(v, 1.0)
    if spec.get("include_zero"):
        v = np.insert(v, 0, 0.0)
    return v


def param_name(model: str, key: str) -> str:
    if key == "disc":
        return DISC_NAME[model]
    if key == "delta":
        return "qh_delta"
    return key


def _axis(model: str, key: str, cfg: dict) -> np.ndarray:
    if key == "delta" and (model not in ("QHN", "QHS") or "qh_delta" not in cfg["grid"]):
        return np.array([1.0])
    return axis_values(cfg["grid"][param_name(model, key)])


def grid(model: str, cfg: dict) -> dict:
    """Flattened grid: dict with arrays per PARAMS key (length n_θ) and 'axes'."""
    axes = tuple(_axis(model, k, cfg) for k in PARAMS)
    mesh = np.meshgrid(*axes, indexing="ij")
    out = {k: m.ravel() for k, m in zip(PARAMS, mesh)}
    out["axes"] = axes
    return out


def table(model: str, kappa: float, cfg: dict, chunk: int = 1500, R: np.ndarray | None = None,
          T: int | None = None, bias: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """log π table [n_θ, T, E_max+1, 4] (float32) for one environment (κ or R), one model and an
    optional per-day logit bias for working (length T)."""
    gr = grid(model, cfg)
    if R is None:
        R = reward_saturating(np.arange(cfg["e_max"] + 1), kappa)
    T = cfg["t_max"] if T is None else T
    n = gr["disc"].size
    n_e = R.size
    out = np.empty((n, T, n_e, 4), dtype=np.float32)
    if model == "QHS":
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)
            out[sl] = log_policy(model, gr["disc"][sl], gr["c"][sl], gr["lam"][sl], R, T, f=gr["f"][sl],
                                 delta=gr["delta"][sl], bias=bias)
        return out, gr
    # naive models: Q does not depend on λ -> compute once per (disc, c, f, δ), then softmax per λ
    d, c, f, dl, lam = gr["axes"]
    D, C, F, DL = (x.ravel() for x in np.meshgrid(d, c, f, dl, indexing="ij"))
    bl = bias_logits(bias, T)[None]
    out = out.reshape(D.size, lam.size, T, n_e, 4)
    for i in range(0, D.size, chunk):
        sl = slice(i, i + chunk)
        if model == "URG":                     # Q of the undiscounted planner; urgency multiplies λ
            Q = naive_q("EXP", np.ones(D[sl].size), C[sl], R, T, F[sl])
            g = urgency(D[sl], T)[:, :, None, None]
        else:
            Q = naive_q(model, D[sl], C[sl], R, T, F[sl], DL[sl])
            g = 1.0
        for j, l in enumerate(lam):
            out[sl, j] = _log_softmax(l * g * Q + bl)
    return out.reshape(n, T, n_e, 4), gr
