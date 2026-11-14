"""Agents that also choose WHEN TO SUBMIT (model v3 candidate; design in docs/model_v3_submission.md).

Motivation (results/deadline_stakes.json): effort peaks on the day a student submits, not on the
deadline day, and nothing is done for that assessment afterwards. The v2 agents ignore submission.
Each day the agent chooses an effort level e ∈ {0, …, 3} AND whether to submit at the end of the day
(s ∈ {0: continue, 1: submit}); action index a = 2·e + s (8 actions). On the deadline day (τ = 0)
submission is forced.

The grade R(E) does not arrive earlier when the work is handed in early: it is valued as received on
the deadline day whatever the submission day. What submission buys is the end of an open task: every
day the task stays open costs h (a holding cost: mental load of an unfinished assignment). A first
version that paid R at submission made every impatient agent submit an empty assignment on day one
(DECISIONS D-058).

Naive planners (as in v2: plan with max over future actions, act with a softmax today). Exponential
value of the plan believed from tomorrow on (factor δ per day):
  G_0(E) = max_e [−cost(e) + R(E+e)]
  G_τ(E) = max_e max( −cost(e) + δ^τ R(E+e),  −cost(e) − h + δ G_{τ−1}(E+e) )
Today's choice values (QHN: weights 1 today, β δ^s later; EXP: β = 1, δ = disc):
  Q_τ(E, e, submit)   = −cost(e) + β δ^τ R(E+e)          (τ ≥ 1; at τ = 0 the reward is today: R(E+e))
  Q_τ(E, e, continue) = −cost(e) − h + β δ G_{τ−1}(E+e)
The cost of effort and the holding cost are immediate, the grade is not: present bias postpones effort
and pushes towards submitting to stop paying h.

Choice rule (two stages, DECISIONS D-058): the effort level follows a softmax with precision λ over
V(e) = max_s Q(e, s) (plus the weekday bias), and the submission decision given e is a logistic choice
with its own precision λ_s: P(submit | e) = σ(λ_s [Q(e, submit) − Q(e, continue)]). A single softmax
over the 8 joint actions makes submission a near coin flip every day at the choice precision of the
fitted populations (λ ≈ 10), so almost every simulated student would submit in the first days.
"""
from __future__ import annotations

import numpy as np

from akrasia.agents import _as_batch, _cost, _log_softmax, bias_logits, next_index

N_ACT = 8                       # (e, s) with a = 2 e + s
EFFORT_OF = np.arange(N_ACT) // 2
SUBMIT_OF = np.arange(N_ACT) % 2


def _two_stage(Qs, Qc, lam, lam_s, bl_tau, last: bool, omega=None, bg_tau=None):
    """log π over the 8 actions from the submit/continue values (effort softmax, then logistic submit).
    With ``omega`` [n] and ``bg_tau`` [4], the observed effort level comes from a background activity
    distribution with probability ω (prereg A10)."""
    V = np.maximum(Qs, Qc)
    log_pe = _log_softmax(lam[:, None, None] * V + bl_tau[None])
    if omega is not None and bg_tau is not None:
        w = omega[:, None, None]
        with np.errstate(divide="ignore"):          # log(0) = −inf for ω = 0 or ω = 1 is intended
            log_pe = np.logaddexp(np.log(w) + np.log(bg_tau)[None, None, :], np.log1p(-w) + log_pe)
    if last:
        log_ps1, log_ps0 = np.zeros_like(Qs), np.full_like(Qs, -np.inf)
    else:
        z = lam_s[:, None, None] * (Qs - Qc)
        log_ps1, log_ps0 = -np.logaddexp(0.0, -z), -np.logaddexp(0.0, z)
    out = np.empty(Qs.shape[:2] + (N_ACT,))
    out[..., 1::2] = log_pe + log_ps1
    out[..., 0::2] = log_pe + log_ps0
    return out


def log_policy_stop(model: str, disc, c, lam, R: np.ndarray, T: int, f=0.0, delta=1.0, h=0.01, lam_s=None,
                    bias=None, dtype=np.float32, plan: str = "max", omega=None, background=None) -> np.ndarray:
    """log π(a | τ, E) as [n, T, E_max+1, 8]; at τ = 0 only submit actions are possible.
    ``lam_s``: precision of the submission decision (default: λ, i.e. the same precision).
    ``plan``: "max" — the plan assumes optimal future choices (as the v2 naive agents); "soft" — the
    continuation value is the expectation under the agent's own noisy future choices with β = 1 (a
    naive agent that knows it is noisy but not that it is present-biased); "soph" — the expectation under the
    choices its present-biased future selves will actually make (sophisticated β-δ; prereg A20). For β = 1,
    "soft" and "soph" coincide.
    ``omega`` (per agent) and ``background`` ([T, 4] level probabilities by τ): background activity
    mixed into the observed effort level (v3b, prereg A10); the agent's plans ignore it."""
    lam_s = lam if lam_s is None else lam_s
    use_bg = omega is not None and background is not None
    omega = 0.0 if omega is None else omega
    disc, c, lam, f, delta, h, lam_s, omega = _as_batch(disc, c, lam, f, delta, h, lam_s, omega)
    bg = np.asarray(background, dtype=np.float64) if use_bg else None
    if model == "HYP":
        if plan != "max":
            raise ValueError("the hyperbolic stopping agent plans with max only")
        return _hyp_stop(disc, c, lam, R, T, f, h, lam_s, bias, omega if use_bg else None, bg).astype(dtype)
    if model == "EXP":
        beta, dl = np.ones_like(disc), disc
    elif model == "QHN":
        beta, dl = disc, delta
    else:
        raise ValueError(f"stopping agent not implemented for {model}")
    if plan not in ("max", "soft", "soph"):
        raise ValueError(f"unknown plan {plan}")
    n = disc.size
    e_max = R.size - 1
    nxt = next_index(e_max)                          # [E+1, 4]
    cost = _cost(c, f)                               # [n, 1, 4]
    Rn = np.broadcast_to(R[nxt], (n, e_max + 1, 4))
    bl = bias_logits(bias, T)                        # [T, 1, 4]
    B, D, Hc = beta[:, None, None], dl[:, None, None], h[:, None, None]
    out = np.empty((n, T, e_max + 1, N_ACT))
    G = None
    for tau in range(T):
        bt = np.repeat(bl[tau], 1, axis=-1)
        if tau == 0:
            Qs = -cost + Rn
            Qc = np.full_like(Qs, -np.inf)
            out[:, 0] = _two_stage(Qs, Qc, lam, lam_s, bt, last=True, omega=omega if use_bg else None,
                                   bg_tau=bg[0] if use_bg else None)
            if plan == "max":
                G = Qs.max(-1)
            else:                                    # own (noisy) deadline-day choice, without background activity
                lp0 = _two_stage(Qs, Qc, lam, lam_s, bt, last=True)
                G = (np.exp(lp0[..., 1::2]) * Qs).sum(-1)
            continue
        dT = D ** tau
        cont = G[:, nxt]
        Qs = -cost + B * dT * Rn
        Qc = -cost - Hc + B * D * cont
        out[:, tau] = _two_stage(Qs, Qc, lam, lam_s, bt, last=False, omega=omega if use_bg else None,
                                 bg_tau=bg[tau] if use_bg else None)
        Ss, Sc = -cost + dT * Rn, -cost - Hc + D * cont          # long-run (β = 1) values
        if plan == "max":
            G = np.maximum(Ss, Sc).max(-1)
        else:
            # "soft": own future policy without present bias; "soph": the policy the present-biased future self
            # will actually follow (sophisticated β-δ, O'Donoghue & Rabin 1999), valued without present bias
            lp1 = _two_stage(Qs, Qc, lam, lam_s, bt, last=False) if plan == "soph" else _two_stage(Ss, Sc, lam, lam_s, bt, last=False)
            G = (np.exp(lp1[..., 1::2]) * Ss + np.exp(lp1[..., 0::2]) * Sc).sum(-1)
    return out.astype(dtype)


def _hyp_stop(k, c, lam, R, T, f, h, lam_s, bias, omega, bg):
    """Naive hyperbolic agent with submission choice (control A13.2). On a day with τ days left it plans
    with weights D(s) = 1/(1 + k s), s = 0 … τ (today = 0, deadline = τ), re-planning every day:
      V_τ(E) = max_e D(τ)[−C(e) + R(E+e)]                                   (deadline day, forced submission)
      V_s(E) = max_e max(−D(s)C(e) + D(τ)R(E+e), −D(s)(C(e) + h) + V_{s+1}(E+e)),   0 < s < τ
      Q(E, e, submit) = −C(e) + D(τ)R(E+e),  Q(E, e, continue) = −C(e) − h + V_1(E+e).
    With k = 0 this is the undiscounted exponential agent (unit test)."""
    n = k.size
    e_max = R.size - 1
    nxt = next_index(e_max)
    cost = _cost(c, f)
    Rn = np.broadcast_to(R[nxt], (n, e_max + 1, 4))
    bl = bias_logits(bias, T)
    Hc = h[:, None, None]
    out = np.empty((n, T, e_max + 1, N_ACT))
    for tau in range(T):
        if tau == 0:
            Qs, Qc = -cost + Rn, np.full((n, e_max + 1, 4), -np.inf)
            out[:, 0] = _two_stage(Qs, Qc, lam, lam_s, bl[0], last=True, omega=omega, bg_tau=None if bg is None else bg[0])
            continue
        D = lambda s: (1.0 / (1.0 + k * s))[:, None, None]
        Dtau = D(tau)
        V = (Dtau * (-cost + Rn)).max(-1)                          # s = τ
        for s_ in range(tau - 1, 0, -1):
            Ds = D(s_)
            V = np.maximum(-Ds * cost + Dtau * Rn, -Ds * (cost + Hc) + V[:, nxt]).max(-1)
        Qs = -cost + Dtau * Rn
        Qc = -cost - Hc + V[:, nxt]
        out[:, tau] = _two_stage(Qs, Qc, lam, lam_s, bl[tau], last=False, omega=omega,
                                 bg_tau=None if bg is None else bg[tau])
    return out


def simulate_stop(logpi: np.ndarray, H: np.ndarray, rng: np.random.Generator):
    """Simulate one window per row. Returns (effort [n, max H] with −1 after submission, submission
    index (day of submission, 0-based from the window start))."""
    n, _, n_e, _ = logpi.shape
    H = np.asarray(H)
    Hm = int(H.max())
    acts = np.full((n, Hm), -1, dtype=np.int8)
    sub_day = np.full(n, -1)
    E = np.zeros(n, dtype=np.int64)
    alive = np.ones(n, dtype=bool)
    cum = np.cumsum(np.exp(logpi.astype(np.float64)), axis=-1)
    rows = np.arange(n)
    for d in range(Hm):
        tau = H - 1 - d
        act = alive & (tau >= 0)
        if not act.any():
            break
        r = rows[act]
        u = rng.random(r.size)[:, None]
        a = np.minimum((u > cum[r, tau[act], E[act]]).sum(-1), N_ACT - 1)
        acts[r, d] = EFFORT_OF[a]
        E[r] = np.minimum(E[r] + EFFORT_OF[a], n_e - 1)
        s = SUBMIT_OF[a] == 1
        sub_day[r[s]] = d
        alive[r[s]] = False
    return acts, sub_day
