"""External test on a randomized deadline experiment (prereg A14).

Hyndman & Bisin (2026) replicated Study 2 of Ariely & Wertenbroch (2002): participants proofread three
texts (≈ 8–9 pages each) over about three weeks and were randomized to evenly spaced experimenter
deadlines (Exogenous), self-chosen deadlines (Endogenous) or a single end deadline (NoDeadlines);
$0.20 per correctly found error, $2 per day late per task (data: ResearchBox 3063, CC BY 4.0,
DOI 10.5281/zenodo.19901824; raw files are downloaded by scripts/45_hb_download.py, never committed).

This module builds daily page sequences and implements the "HB agents": naive planners that choose how
many pages to proofread each day (cost c a² + f [a > 0]) for money paid after the late window (r per
completed page, −$2 per task and late day), with softmax choices. EXPc: (δ, c, f, λ); QHN: (β, δ, c, f, λ).
"""
from __future__ import annotations

import glob
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

LATE_DAYS = 4                     # days after the end during which late work is modelled (observed: ≤ 3)
PENALTY = 2.0                     # $ per task per day late
TS = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d")

SESSIONS = {  # study -> session -> end of the experiment (local time used by the platform)
    "main": {1: "2025-02-20 19:00", 2: "2025-02-25 19:00"},
    "supp": {1: "2024-02-23 17:00", 2: "2024-02-27 19:00"},
}


# ----------------------------------------------------------------------------- data
def _tau(ts, end):
    """Days left before the end: τ = floor((end − t) / 24 h) (τ < 0: late). Scalar or array input."""
    end = pd.Timestamp(end)
    if isinstance(ts, (str, pd.Timestamp)):
        return int(np.floor((end - pd.Timestamp(ts)).total_seconds() / 86400))
    t = pd.to_datetime(pd.Series(list(ts)))
    return np.floor((end - t).dt.total_seconds().to_numpy() / 86400).astype(int)


def _read_main(root: str):
    d = f"{root}/main/Data-Main-Study"
    pe = pd.read_excel(f"{d}/Session_02_PE.xlsx")            # contains both sessions (A14 note)
    psl = pd.concat([pd.read_excel(f"{d}/Session-0{s}-PSL.xlsx") for s in (1, 2)], ignore_index=True)
    perf = pd.concat([pd.read_stata(f"{d}/SummaryPerformance-NR-0{s}.dta") for s in (1, 2)], ignore_index=True)
    return pe, psl, perf


def _read_supp(root: str):
    d = f"{root}/supp/Data-Supplemental-Study"
    pes, psls = [], []
    for f in sorted(glob.glob(f"{d}/*-PE.xlsx")):
        name = f.split("/")[-1]
        treat = {"exogenous": "Exogenous", "endogenous": "Endogenous", "nodeadlines": "NoDeadlines"}[name.split("-")[0].lower()]
        sess = int(re.search(r"S(\d)", name).group(1))
        x = pd.read_excel(f)
        x["Treatment"], x["Session"] = treat, sess
        pes.append(x)
        p = pd.read_excel(f.replace("-PE.xlsx", "-PSL.xlsx"))
        p["Treatment"], p["Session"] = treat, sess
        psls.append(p)
    perf = []
    for f in sorted(glob.glob(f"{d}/*.dta")):
        x = pd.read_stata(f)
        if {"errorsFound", "taskNum"} <= set(x.columns):
            pc = "ParticipantCode" if "ParticipantCode" in x.columns else "Participant Code"
            perf.append(x.rename(columns={pc: "ParticipantCode"})[["ParticipantCode", "taskNum", "errorsFound"]])
    perf = pd.concat(perf, ignore_index=True).drop_duplicates() if perf else pd.DataFrame(
        columns=["ParticipantCode", "taskNum", "errorsFound"])
    return pd.concat(pes, ignore_index=True), pd.concat(psls, ignore_index=True), perf


@dataclass
class Participant:
    study: str
    session: int
    code: str
    treatment: str
    lengths: tuple[int, int, int]          # pages per task
    deadlines: tuple[int, int, int]        # deadline day of each task (τ index, ≥ 0)
    tau_start: int                         # first day of the session (τ index)
    pages: np.ndarray                      # pages submitted on each day τ = tau_start … −LATE_DAYS
    task_done_tau: tuple                   # τ of the day each task's last page was submitted (None: never)
    errors_found: float                    # total correctly found errors (NaN if unknown)


def load(study: str, root: str = "data/raw/hyndman_bisin/extracted") -> list[Participant]:
    pe, psl, perf = (_read_main if study == "main" else _read_supp)(root)
    pe = pe.drop_duplicates("Participant Code")
    psl = psl[psl["Stepgroup Label"].astype(str).str.match(r"Task\d") & psl["submitTime"].notna()].copy()
    perf_by = perf.groupby("ParticipantCode")["errorsFound"].sum() if len(perf) else pd.Series(dtype=float)
    out = []
    for sess, g in pe.groupby("Session"):
        end = SESSIONS[study][int(sess)]
        ps = psl[psl["Session"] == sess]
        tau_start = int(_tau(ps["submitTime"], end).max()) if len(ps) else 20
        # first day of the session: earliest page activity of anyone in the session
        first = [t for v in ps["enterTime"].dropna().astype(str) for t in TS.findall(v)]
        if first:
            tau_start = max(tau_start, int(_tau(min(first), end)))
        for _, r in g.iterrows():
            lengths = tuple(int(r[f"lengthTask{k}"]) if pd.notna(r[f"lengthTask{k}"]) else 9 for k in (1, 2, 3))
            dl = []
            for k in (1, 2, 3):
                v = r[f"deadline{k}Set"]
                dl.append(max(0, int(_tau(str(v).replace("T", " "), end))) if pd.notna(v) else 0)
            mine = ps[ps["Participant Code"] == r["Participant Code"]]
            taus = _tau(mine["submitTime"], end) if len(mine) else np.zeros(0, int)
            taus = np.clip(taus, -LATE_DAYS, tau_start)
            days = np.arange(tau_start, -LATE_DAYS - 1, -1)
            pages = np.array([(taus == t).sum() for t in days], dtype=np.int64)
            done = []
            for k in (1, 2, 3):
                mk = mine[mine["Stepgroup Label"] == f"Task{k}"]
                if len(mk) >= lengths[k - 1]:
                    done.append(int(np.clip(_tau(mk["submitTime"], end), -LATE_DAYS, tau_start).min()))
                else:
                    done.append(None)
            out.append(Participant(study, int(sess), str(r["Participant Code"]), str(r["Treatment"]), lengths,
                                   tuple(dl), tau_start, pages, tuple(done),
                                   float(perf_by.get(r["Participant Code"], np.nan))))
    return out


def earnings_per_page(parts: list[Participant]) -> float:
    """$0.20 × correctly found errors per completed page, NoDeadlines participants with known performance."""
    e = [(p.errors_found, p.pages.sum()) for p in parts if p.treatment == "NoDeadlines"
         and not np.isnan(p.errors_found) and p.pages.sum() > 0]
    return 0.20 * sum(x for x, _ in e) / sum(n for _, n in e)


# ----------------------------------------------------------------------------- agents
@dataclass(frozen=True)
class Env:
    tau_start: int
    lengths: tuple[int, int, int]
    deadlines: tuple[int, int, int]
    r: float                                # $ per completed page

    @property
    def total(self) -> int:
        return int(sum(self.lengths))

    @property
    def days(self) -> np.ndarray:
        return np.arange(self.tau_start, -LATE_DAYS - 1, -1)

    def penalty(self, tau: int, P: np.ndarray) -> np.ndarray:
        """$ penalty for the end of day τ given pages done P: $2 per task not finished after its deadline day."""
        cum = np.cumsum(self.lengths)
        return PENALTY * sum(((P < cum[k]) & (tau < self.deadlines[k])).astype(float) for k in range(3))


def env_of(p: Participant, r: float, deadlines=None) -> Env:
    return Env(p.tau_start, p.lengths, tuple(deadlines) if deadlines is not None else p.deadlines, r)


def log_policy(model: str, th: dict, env: Env, dtype=np.float32) -> np.ndarray:
    """log π(a | day, P) as [n, n_days, P_tot+1, P_tot+1] (a = pages today; infeasible a: −inf).

    Naive planner with exponential beliefs (factor δ); money is valued at the payment date (one day after
    the late window); QHN discounts everything after today by β. th: arrays disc (δ for EXP, β for QHN),
    delta (QHN), c, f, lam."""
    n = th["lam"].size
    beta = np.ones(n) if model == "EXP" else th["disc"]
    dl = th["disc"] if model == "EXP" else th["delta"]
    c, f, lam = th["c"], th["f"], th["lam"]
    Pt = env.total
    A = np.arange(Pt + 1)
    P = np.arange(Pt + 1)
    nxt = P[:, None] + A[None, :]                                  # [P, A]
    feas = nxt <= Pt
    nxt_c = np.minimum(nxt, Pt)
    cost = c[:, None, None] * A[None, None, :] ** 2 + f[:, None, None] * (A > 0)[None, None, :]   # [n,1,A]
    days = env.days
    tau_pay = -LATE_DAYS - 1
    G = env.r * P[None, :].astype(float) * np.ones((n, 1))           # value at the payment date
    out = np.empty((n, days.size, Pt + 1, Pt + 1), dtype=dtype)
    for i in range(days.size - 1, -1, -1):                           # from the last late day back to the start
        tau = days[i]
        w = dl[:, None, None] ** (tau - tau_pay)                     # weight of money at payment, seen from day τ
        pen = env.penalty(tau, nxt_c)[None]                          # [1,P,A]
        future = -w * pen + dl[:, None, None] * G[:, nxt_c]          # [n,P,A]
        val = np.where(feas[None], -cost + future, -np.inf)
        Q = np.where(feas[None], -cost + beta[:, None, None] * future, -np.inf)
        z = lam[:, None, None] * Q
        z = z - z.max(-1, keepdims=True)
        out[:, i] = (z - np.log(np.exp(z).sum(-1, keepdims=True))).astype(dtype)
        G = val.max(-1)
    return out


def observed_days(p: Participant):
    """(day index, pages done before the day, pages that day) until all tasks are done."""
    P, rows = 0, []
    for i, a in enumerate(p.pages):
        if P >= sum(p.lengths):
            break
        a = int(min(a, sum(p.lengths) - P))
        rows.append((i, P, a))
        P += a
    return rows


def loglik(parts: list[Participant], tab: np.ndarray) -> np.ndarray:
    """[n_parts, n_θ] log-likelihood of the observed daily pages (all participants share tab's env)."""
    out = np.zeros((len(parts), tab.shape[0]))
    for j, p in enumerate(parts):
        rows = observed_days(p)
        if rows:
            i, P, a = map(np.asarray, zip(*rows))
            out[j] = tab[:, i, P, a].astype(np.float64).sum(1)
    return out


def simulate(logpi: np.ndarray, env: Env, rng: np.random.Generator) -> np.ndarray:
    """Simulate one participant per row of logpi [n, days, P+1, A+1]; returns pages per day [n, days]."""
    n, nd, Pp1, _ = logpi.shape
    P = np.zeros(n, dtype=np.int64)
    pages = np.zeros((n, nd), dtype=np.int64)
    cum = np.cumsum(np.exp(logpi.astype(np.float64)), axis=-1)
    for i in range(nd):
        u = rng.random(n)[:, None]
        a = (u > cum[np.arange(n), i, P]).sum(-1)
        a = np.minimum(a, Pp1 - 1 - P)
        pages[:, i] = a
        P = P + a
    return pages
