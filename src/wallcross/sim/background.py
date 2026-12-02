"""Email generation: self-exciting pair processes simulated by thinning.

Every communicating pair is a *stream* with a total message rate, an active window and a
kind. For each stream:

0. Work pairs alternate between active episodes and dormant periods
   (fitted to Enron's within-pair gaps); spontaneous messages occur only while active.
1. Immigrant (spontaneous) messages follow an inhomogeneous Poisson process with intensity
   ``mu_s * g(t) * W_a(t) * W_b(t) * M_s(t)``, simulated by Lewis-Shedler thinning:
   - ``g``: Enron-fitted hour-of-week profile x monthly season;
   - ``W``: workload factor of a staff end while exposed (non-deal streams only);
   - ``M``: tip multiplier rho on tipped personal pairs (multiplicative form).
2. Each message spawns Poisson(sum a_k) offspring; each offspring's delay comes from
   kernel k with probability a_k / sum a, then Exp(omega_k) (Hawkes branching
   representation; multi-timescale exponential kernel fitted to Enron). An offspring is a
   reply with probability ``reply_prob``.
3. Work and deal-team messages get extra recipients from the Enron recipients-per-message
   distribution, drawn from the sender's recent work correspondents / the deal team.

``mu_s = rate_s * (1 - sum a)`` so the long-run total rate matches the fitted pair rate; for
streams that receive extra recipients it is further divided by the mean recipients per
message, because the fitted pair rate counts cc appearances.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

KINDS = ["work", "personal", "team", "wg", "crossed"]
K_WORK, K_PERSONAL, K_TEAM, K_WG, K_CROSSED = range(5)


@dataclass
class Streams:
    a: np.ndarray  # address index (int)
    b: np.ndarray
    rate: np.ndarray  # total messages/day
    t0: np.ndarray  # active window, days
    t1: np.ndarray
    kind: np.ndarray  # index into KINDS
    deal: np.ndarray  # deal index, -1 if none

    def __len__(self) -> int:
        return len(self.a)


def apply_intervals(
    keys: np.ndarray,
    t: np.ndarray,
    ikeys: np.ndarray,
    istart: np.ndarray,
    iend: np.ndarray,
    ivalue: np.ndarray,
    combine: Callable[[np.ndarray, float], np.ndarray],
) -> np.ndarray:
    """For each (key, t), combine the values of all intervals with that key covering t.

    Points covered by no interval get 1.0. ``combine`` is np.minimum or np.maximum.
    """
    out = np.ones(len(t))
    if len(t) == 0 or len(ikeys) == 0:
        return out
    order = np.lexsort((t, keys))
    ks, ts = keys[order], t[order]
    vals = np.ones(len(t))
    iorder = np.argsort(ikeys, kind="stable")
    ik, ist, ien, iv = ikeys[iorder], istart[iorder], iend[iorder], ivalue[iorder]
    for key in np.unique(ik):
        lo, hi = np.searchsorted(ks, key, "left"), np.searchsorted(ks, key, "right")
        if lo == hi:
            continue
        seg = ts[lo:hi]
        j0, j1 = np.searchsorted(ik, key, "left"), np.searchsorted(ik, key, "right")
        for s, e, v in zip(ist[j0:j1], ien[j0:j1], iv[j0:j1], strict=True):
            a, b = lo + np.searchsorted(seg, s, "left"), lo + np.searchsorted(seg, e, "left")
            vals[a:b] = combine(vals[a:b], v)
    out[order] = vals
    return out


def active_intervals(
    streams: Streams, episodes: dict[str, float] | None, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Intervals in which each stream can produce spontaneous messages.

    Work streams alternate between active and dormant periods
    (exponential lengths, mean ``on_days`` active, duty cycle ``duty``), starting in the
    stationary state; while active their rate is boosted by 1 / duty so the long-run
    rate is unchanged. Other streams (deal traffic) are active over their whole window.

    Returns (stream, start, end, boost) arrays.
    """
    S = len(streams)
    epi = (streams.kind == K_WORK) if episodes and episodes.get("on_days") else np.zeros(S, bool)
    plain = np.flatnonzero(~epi & (streams.t1 > streams.t0))
    out_sid, out_t0, out_t1 = [plain], [streams.t0[plain]], [streams.t1[plain]]
    out_boost = [np.ones(len(plain))]
    idx = np.flatnonzero(epi)
    if len(idx):
        on, duty = float(episodes["on_days"]), float(episodes["duty"])
        off = on * (1.0 - duty) / duty
        span = float((streams.t1[idx] - streams.t0[idx]).max())
        n_cyc = int(np.ceil(span / (on + off) * 1.5)) + 5
        on_len = rng.exponential(on, size=(len(idx), n_cyc))
        off_len = rng.exponential(off, size=(len(idx), n_cyc)) if off > 0 else np.zeros_like(on_len)
        # Stationary start: a random point inside the first cycle.
        lead = -rng.random(len(idx)) * (on_len[:, 0] + off_len[:, 0])
        starts = lead[:, None] + np.concatenate(
            [np.zeros((len(idx), 1)), np.cumsum(on_len + off_len, axis=1)[:, :-1]], axis=1
        )
        a0 = streams.t0[idx][:, None] + starts
        a1 = a0 + on_len
        lo = np.maximum(a0, streams.t0[idx][:, None])
        hi = np.minimum(a1, streams.t1[idx][:, None])
        ok = hi > lo
        rows = np.broadcast_to(idx[:, None], ok.shape)
        out_sid.append(rows[ok])
        out_t0.append(lo[ok])
        out_t1.append(hi[ok])
        out_boost.append(np.full(int(ok.sum()), 1.0 / duty))
    sid = np.concatenate(out_sid)
    order = np.argsort(sid, kind="stable")
    return (
        sid[order],
        np.concatenate(out_t0)[order],
        np.concatenate(out_t1)[order],
        np.concatenate(out_boost)[order],
    )


class Profile:
    """g(t) = hour-of-week profile x monthly profile; t in days from a Monday 00:00."""

    def __init__(self, how: list[float], monthly: list[float], start: str, days: int):
        self.how = np.asarray(how, dtype=float)
        self.monthly = np.asarray(monthly, dtype=float)
        self.month_of_day = pd.date_range(start, periods=days + 2, freq="D").month.to_numpy() - 1
        self.max = float(self.how.max() * self.monthly.max())

    def __call__(self, t: np.ndarray) -> np.ndarray:
        how = np.floor((t % 7.0) * 24.0).astype(int) % 168
        day = np.clip(np.floor(t).astype(int), 0, len(self.month_of_day) - 1)
        return self.how[how] * self.monthly[self.month_of_day[day]]


def simulate(
    streams: Streams,
    profile: Profile,
    workload: pd.DataFrame,
    tips: pd.DataFrame,
    hawkes: dict[str, float],
    mean_recipients: float,
    reply_prob: float,
    horizon: float,
    rng: np.random.Generator,
    episodes: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Return events: t (days), stream, sender_is_a (bool), sorted by (t, stream)."""
    k_a = np.array([k["a"] for k in hawkes["kernels"]], dtype=float)
    k_w = np.array([k["omega_per_day"] for k in hawkes["kernels"]], dtype=float)
    a_br = float(k_a.sum())
    S = len(streams)
    div = np.where(np.isin(streams.kind, [K_WORK, K_TEAM]), mean_recipients, 1.0)
    mu = streams.rate * (1.0 - a_br) / div

    mult = tips[tips["form"] == "multiplicative"]
    mmax = np.ones(S)
    if len(mult):
        np.maximum.at(mmax, mult["stream"].to_numpy(), np.maximum(mult["rho"].to_numpy(), 1.0))

    # 1. Thinning, within each stream's active intervals.
    i_sid, i_t0, i_t1, i_boost = active_intervals(streams, episodes, rng)
    dur = i_t1 - i_t0
    n = rng.poisson(mu[i_sid] * i_boost * profile.max * mmax[i_sid] * dur)
    sid = np.repeat(i_sid, n)
    t = np.repeat(i_t0, n) + rng.random(len(sid)) * np.repeat(dur, n)
    accept = profile(t) / profile.max
    uses_workload = np.isin(streams.kind[sid], [K_WORK, K_PERSONAL])
    if len(workload):
        wk = workload["pidx"].to_numpy()
        ws, we, wf = (workload[c].to_numpy() for c in ("start", "end", "factor"))
        for end in (streams.a, streams.b):
            f = apply_intervals(end[sid], t, wk, ws, we, wf, np.minimum)
            accept *= np.where(uses_workload, f, 1.0)
    if len(mult):
        m = apply_intervals(
            sid,
            t,
            mult["stream"].to_numpy(),
            mult["start"].to_numpy(),
            mult["end"].to_numpy(),
            mult["rho"].to_numpy(),
            np.maximum,
        )
        accept *= m / mmax[sid]
    keep = rng.random(len(sid)) < accept
    sid, t = sid[keep], t[keep]

    # Burst-form tips: extra immigrant messages in the first 14 days of the window.
    burst = tips[tips["form"] == "burst"]
    if len(burst):
        k = burst["clusters"].to_numpy().astype(int)
        bs = np.repeat(burst["stream"].to_numpy(), k)
        b0 = np.repeat(burst["start"].to_numpy(), k)
        b1 = np.minimum(np.repeat(burst["end"].to_numpy(), k), b0 + 14.0)
        sid = np.concatenate([sid, bs])
        t = np.concatenate([t, b0 + rng.random(len(bs)) * (b1 - b0)])

    is_a = rng.random(len(sid)) < 0.5

    # 2. Offspring (replies and follow-ups), generation by generation.
    all_sid, all_t, all_a = [sid], [t], [is_a]
    p_sid, p_t, p_a = sid, t, is_a
    while len(p_sid):
        nc = rng.poisson(a_br, size=len(p_sid))
        c_sid, c_t, c_a = np.repeat(p_sid, nc), np.repeat(p_t, nc), np.repeat(p_a, nc)
        which = rng.choice(len(k_a), size=len(c_t), p=k_a / a_br)
        c_t = c_t + rng.exponential(1.0 / k_w[which])
        flip = rng.random(len(c_t)) < reply_prob
        c_a = np.where(flip, ~c_a, c_a)
        ok = c_t < horizon
        p_sid, p_t, p_a = c_sid[ok], c_t[ok], c_a[ok]
        all_sid.append(p_sid)
        all_t.append(p_t)
        all_a.append(p_a)

    ev = pd.DataFrame(
        {
            "t": np.concatenate(all_t),
            "stream": np.concatenate(all_sid),
            "sender_is_a": np.concatenate(all_a),
        }
    )
    ev = ev[(ev["t"] >= 0) & (ev["t"] < horizon)]
    return ev.sort_values(["t", "stream"], kind="stable").reset_index(drop=True)


def to_emails(
    ev: pd.DataFrame,
    streams: Streams,
    neighbours: list[np.ndarray],
    teams: list[np.ndarray],
    recipients_pmf: list[float],
    cc_kind_probs: dict[str, float],
    rng: np.random.Generator,
    recent_k: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Turn events into emails, recipients (to/cc/bcc) and truth metadata."""
    sid = ev["stream"].to_numpy()
    is_a = ev["sender_is_a"].to_numpy()
    sender = np.where(is_a, streams.a[sid], streams.b[sid])
    primary = np.where(is_a, streams.b[sid], streams.a[sid])
    kind = streams.kind[sid]
    deal = streams.deal[sid]
    n = len(ev)
    email_id = np.arange(n, dtype=np.int64)

    pmf = np.asarray(recipients_pmf, dtype=float)
    k = rng.choice(np.arange(1, len(pmf) + 1), size=n, p=pmf / pmf.sum())
    extra = np.where(np.isin(kind, [K_WORK, K_TEAM]), k - 1, 0)

    kinds = list(cc_kind_probs)
    kp = np.array([cc_kind_probs[x] for x in kinds], dtype=float)
    r_id, r_who, r_kind = [email_id], [primary], [np.full(n, "to", dtype=object)]
    ex_id, ex_who = [], []
    # Work-email cc's go to the sender's RECENT work correspondents (people they are
    # actively working with), falling back to all ties; deal email cc's the deal team.
    recent: dict[int, list[int]] = {}
    is_work = kind == K_WORK
    for e in range(n):
        if extra[e]:
            if is_work[e]:
                pool = np.array(recent.get(int(sender[e]), []), dtype=int)
                pool = pool[(pool != sender[e]) & (pool != primary[e])]
                if len(pool) == 0:
                    pool = neighbours[sender[e]]
            else:
                pool = teams[deal[e]]
            pool = pool[(pool != sender[e]) & (pool != primary[e])]
            if len(pool):
                pick = rng.choice(pool, size=min(int(extra[e]), len(pool)), replace=False)
                ex_id.append(np.full(len(pick), e, dtype=np.int64))
                ex_who.append(pick)
        if is_work[e]:
            u, v = int(sender[e]), int(primary[e])
            for x, y in ((u, v), (v, u)):
                lst = recent.setdefault(x, [])
                if y in lst:
                    lst.remove(y)
                lst.append(y)
                if len(lst) > recent_k:
                    lst.pop(0)
    if ex_id:
        ids, who = np.concatenate(ex_id), np.concatenate(ex_who)
        r_id.append(ids)
        r_who.append(who)
        r_kind.append(
            np.array(kinds, dtype=object)[rng.choice(len(kinds), len(ids), p=kp / kp.sum())]
        )

    emails = pd.DataFrame({"email_id": email_id, "t": ev["t"].to_numpy(), "sender": sender})
    recips = pd.DataFrame(
        {
            "email_id": np.concatenate(r_id),
            "recipient": np.concatenate(r_who),
            "kind": np.concatenate(r_kind),
        }
    ).sort_values(["email_id"], kind="stable")
    meta = pd.DataFrame(
        {"email_id": email_id, "stream": sid, "stream_kind": np.array(KINDS)[kind], "deal": deal}
    )
    return emails, recips.reset_index(drop=True), meta
