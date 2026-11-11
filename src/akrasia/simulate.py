"""Experiment 4 — do interim deadlines help? SIMULATION of calibrated agents (CLAUDE.md §7).

A schedule splits the horizon H into consecutive segments, each ending with a deadline. Effort
counts only toward the current segment. Segment j of length L_j gets reward weight w_j = L_j / H
and reward w_j · (1 − exp(−E_j / (κ w_j))): the same total task and total maximum reward as the
single deadline (S0), split in proportion to time ("each deadline requires its share of the work").
Because segments are separable, an agent's behaviour in a segment only depends on that segment.
Nothing here is evidence about humans (§1.3).
"""
from __future__ import annotations

from itertools import pairwise

import numpy as np

from akrasia.agents import COST_SHAPE, log_policy, reward_saturating


def even_segments(H: int, n_deadlines: int) -> list[int]:
    return [len(a) for a in np.array_split(np.arange(H), n_deadlines)]


def segments_from_positions(H: int, positions: tuple[int, ...]) -> list[int]:
    cuts = [0, *sorted(positions), H]
    return [b - a for a, b in pairwise(cuts)]


def simulate_segment(logpi: np.ndarray, n_runs: int, rng: np.random.Generator) -> np.ndarray:
    """logpi [n, L, E+1, 4] for a segment of length L (τ = L−1 … 0). Returns actions [n, runs, L]."""
    n, L, n_e, _ = logpi.shape
    cum = np.cumsum(np.exp(logpi.astype(np.float64)), axis=-1)
    E = np.zeros((n, n_runs), dtype=np.int64)
    acts = np.empty((n, n_runs, L), dtype=np.int8)
    agent = np.arange(n)[:, None]
    for d in range(L):
        tau = L - 1 - d
        u = rng.random((n, n_runs))[..., None]
        a = np.minimum((u > cum[agent, tau, E]).sum(-1), 3)
        acts[:, :, d] = a
        E = np.minimum(E + a, n_e - 1)
    return acts


def _nanmean_rows(x: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(x)
    cnt = ok.sum(1)
    return np.where(cnt > 0, np.where(ok, x, 0).sum(1) / np.maximum(cnt, 1), np.nan)


def segment_bias(bias7, H: int, seg_lengths: list[int]) -> list:
    """Weekday bias for each segment, indexed by the segment's own τ.

    ``bias7[r]`` is the bias on days whose distance to the FINAL deadline is ≡ r (mod 7) (the
    weekday convention of `akrasia.weekday`). A segment ending on day D (counted from the start)
    has τ_seg = τ_final − (H − D)."""
    if bias7 is None:
        return [None] * len(seg_lengths)
    b7 = np.asarray(bias7, dtype=np.float64)
    out, end = [], 0
    for L in seg_lengths:
        end += L
        out.append(b7[(np.arange(L) + (H - end)) % 7])
    return out


def run_schedule(model: str, theta: dict, kappa: float, H: int, seg_lengths: list[int], n_runs: int,
                 rng: np.random.Generator, c: float, last_days: int = 3, threshold: float = 0.8,
                 bias7=None) -> dict:
    """Simulate n agents (arrays in theta: disc, f, lam and optionally delta) under one schedule.
    Per-agent outcomes. ``bias7``: optional weekday bias (see `segment_bias`)."""
    n = theta["disc"].size
    delta = theta.get("delta", np.ones(n))
    total_reward = np.zeros((n, n_runs))
    total_cost = np.zeros((n, n_runs))
    total_effort = np.zeros((n, n_runs))
    last_effort = np.zeros((n, n_runs))
    for L, bseg in zip(seg_lengths, segment_bias(bias7, H, seg_lengths)):
        w = L / H
        e_max = 3 * L
        R = w * reward_saturating(np.arange(e_max + 1), kappa * w)
        lp = log_policy(model, theta["disc"], c, theta["lam"], R, L, f=theta["f"], delta=delta, bias=bseg)
        acts = simulate_segment(lp, n_runs, rng)
        E = acts.sum(-1)
        total_reward += R[np.minimum(E, e_max)]
        total_cost += (c * COST_SHAPE[acts] + theta["f"][:, None, None] * (acts > 0)).sum(-1)
        total_effort += E
        last_effort += acts[:, :, -last_days:].sum(-1)
    return {
        "completion": (total_reward >= threshold).mean(1),
        "mean_reward": total_reward.mean(1),
        # share of effort in the last days before each deadline, over runs with any effort (NaN if none)
        "last_days_share": _nanmean_rows(np.where(total_effort > 0, last_effort / np.maximum(total_effort, 1), np.nan)),
        "long_run_utility": (total_reward - total_cost).mean(1),
    }


def qhs_expected_value(theta: dict, kappa: float, H: int, seg_lengths: list[int], c: float, bias7=None) -> np.ndarray:
    """Long-run expected value W of a schedule for sophisticated agents, from the start (δ from
    theta, default 1; weekday bias optional).

    Used for S3 (self-chosen deadlines): a sophisticated agent knows how its future selves will
    behave in each schedule and picks the one with the highest W (β applies equally to all
    schedules' future payoffs, so it does not change the ranking except through today's action,
    which we neglect)."""
    from akrasia.agents import _cost, _log_softmax, bias_logits, next_index
    n = theta["disc"].size
    delta = theta.get("delta", np.ones(n))[:, None, None]
    total = np.zeros(n)
    end = 0
    for L, bseg in zip(seg_lengths, segment_bias(bias7, H, seg_lengths)):
        end += L
        w = L / H
        e_max = 3 * L
        R = w * reward_saturating(np.arange(e_max + 1), kappa * w)
        nxt = next_index(e_max)
        cost = _cost(np.full(n, c), theta["f"])
        beta, lam = theta["disc"][:, None, None], theta["lam"][:, None, None]
        bl = bias_logits(bseg, L)
        W = None
        for tau in range(L):
            if tau == 0:
                cont = np.broadcast_to(R[nxt], (n, e_max + 1, 4))
                q, fut = -cost + cont, cont
            else:
                cont = W[:, nxt]
                q, fut = -cost + beta * delta * cont, delta * cont
            lp = _log_softmax(lam * q + bl[tau][None])
            W = (np.exp(lp) * (-cost + fut)).sum(-1)
        # value of a later segment is discounted by δ^(days until it starts) from the start
        total += W[:, 0] * (theta.get("delta", np.ones(n)) ** (end - L))
    return total
