"""Parameter grids and precomputed policy tables (CLAUDE.md §6.4).

Grid axes: discount ("disc": δ, k or β), c (quadratic effort cost), f (fixed cost of starting,
DECISIONS.md D-022) and λ (inverse temperature). Flattened order: disc, c, f, λ (λ fastest).
"""
from __future__ import annotations

import numpy as np

from akrasia.agents import DISC_NAME, _log_softmax, log_policy, naive_q, reward_saturating

PARAMS = ("disc", "c", "f", "lam")


def axis_values(spec: dict) -> np.ndarray:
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
    return DISC_NAME[model] if key == "disc" else key


def grid(model: str, cfg: dict) -> dict:
    """Flattened grid: dict with arrays 'disc', 'c', 'f', 'lam' (length n_θ) and 'axes'."""
    g = cfg["grid"]
    axes = tuple(axis_values(g[param_name(model, k)]) for k in PARAMS)
    mesh = np.meshgrid(*axes, indexing="ij")
    out = {k: m.ravel() for k, m in zip(PARAMS, mesh)}
    out["axes"] = axes
    return out


def table(model: str, kappa: float, cfg: dict, chunk: int = 1500, R: np.ndarray | None = None,
          T: int | None = None) -> tuple[np.ndarray, dict]:
    """log π table [n_θ, T, E_max+1, 4] (float32) for one environment (κ or R) and one model."""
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
            out[sl] = log_policy(model, gr["disc"][sl], gr["c"][sl], gr["lam"][sl], R, T, f=gr["f"][sl])
        return out, gr
    # naive models: Q does not depend on λ -> compute once per (disc, c, f), then softmax for each λ
    d, c, f, lam = gr["axes"]
    D, C, F = np.meshgrid(d, c, f, indexing="ij")
    out = out.reshape(D.size, lam.size, T, n_e, 4)
    for i in range(0, D.size, chunk):
        sl = slice(i, i + chunk)
        Q = naive_q(model, D.ravel()[sl], C.ravel()[sl], R, T, F.ravel()[sl])
        for j, l in enumerate(lam):
            out[sl, j] = _log_softmax(l * Q)
    return out.reshape(n, T, n_e, 4), gr
