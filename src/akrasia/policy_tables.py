"""Parameter grids and precomputed policy tables (CLAUDE.md §6.4)."""
from __future__ import annotations

import numpy as np

from akrasia.agents import DISC_NAME, _log_softmax, log_policy, naive_q, reward_saturating


def axis_values(spec: dict) -> np.ndarray:
    kind, lo, hi, n = spec["kind"], spec["lo"], spec["hi"], spec["n"]
    if kind == "lin":
        v = np.linspace(lo, hi, n)
    elif kind == "geom":
        v = np.geomspace(lo, hi, n)
    elif kind == "one_minus_geom":
        v = np.sort(1.0 - np.geomspace(lo, hi, n))
        if spec.get("include_one"):
            v = np.append(v, 1.0)
    else:
        raise ValueError(kind)
    return v


def grid(model: str, cfg: dict) -> dict[str, np.ndarray]:
    """Flattened grid: dict of arrays of length n_θ ('disc', 'c', 'lam'), order disc-major."""
    g = cfg["grid"]
    d = axis_values(g[DISC_NAME[model]])
    c = axis_values(g["c"])
    lam = axis_values(g["lam"])
    D, C, L = np.meshgrid(d, c, lam, indexing="ij")
    return {"disc": D.ravel(), "c": C.ravel(), "lam": L.ravel(), "axes": (d, c, lam)}


def table(model: str, kappa: float, cfg: dict, chunk: int = 1500) -> tuple[np.ndarray, dict]:
    """log π table [n_θ, T, E_max+1, 4] (float32) for one module (κ) and one model."""
    gr = grid(model, cfg)
    R = reward_saturating(np.arange(cfg["e_max"] + 1), kappa)
    n = gr["disc"].size
    T, n_e = cfg["t_max"], cfg["e_max"] + 1
    out = np.empty((n, T, n_e, 4), dtype=np.float32)
    if model == "QHS":
        for i in range(0, n, chunk):
            sl = slice(i, i + chunk)
            out[sl] = log_policy(model, gr["disc"][sl], gr["c"][sl], gr["lam"][sl], R, T)
        return out, gr
    # naive models: Q does not depend on λ -> compute once per (disc, c), then softmax for each λ
    d, c, lam = gr["axes"]
    D, C = np.meshgrid(d, c, indexing="ij")
    Q = naive_q(model, D.ravel(), C.ravel(), R, T)                      # [n_d * n_c, T, E, 4]
    out = out.reshape(D.size, lam.size, T, n_e, 4)
    for j, l in enumerate(lam):
        out[:, j] = _log_softmax(l * Q)
    out = out.reshape(n, T, n_e, 4)
    return out, gr
