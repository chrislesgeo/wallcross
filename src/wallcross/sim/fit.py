"""Fit background-email statistics to Enron. Writes ``configs/fits/enron_background.json``.

Only aggregates are written (profiles, distribution parameters), never addresses or text.

Fitted quantities:
- ``how_profile``: 168 hour-of-week activity multipliers (mean 1), sender-local time.
- ``recipients_pmf``: P(number of internal recipients = 1..20) per internal message.
- ``pair_rate``: lognormal (mu, sigma) of undirected pair message rates per day, for pairs
  involving a mailbox owner (the only fully recorded ego networks).
- ``degree``: lognormal (mu, sigma) and median of mailbox owners' one-year internal degree.
- ``owner_daily_volume``: median distinct internal messages per day per mailbox owner.
- ``hawkes``: pooled three-timescale exponential self-excitation (fast = threads, medium =
  same-day follow-ups, slow = multi-day episodes; branching ratio a and decay omega per
  day for each) with a per-pair hour-of-week-modulated baseline. See Fox et al., JASA 2016.

Usage: ``python -m wallcross.sim.fit``
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from wallcross.sim import background as bg
from wallcross.sim.reference import enron_internal, enron_mailbox_owners, load_enron, pair_gaps

OUT = Path("configs/fits/enron_background.json")
DAY = 86400.0


def how_profile(msgs: pd.DataFrame) -> list[float]:
    counts = np.bincount(msgs["how"].to_numpy(), minlength=168).astype(float)
    counts += 1.0  # avoid zero-intensity hours
    return (counts / counts.mean()).round(4).tolist()


def recipients_pmf(internal: pd.DataFrame, max_k: int = 20) -> list[float]:
    k = internal.groupby("msg").size().clip(upper=max_k).to_numpy()
    pmf = np.bincount(k, minlength=max_k + 1)[1:].astype(float)
    return (pmf / pmf.sum()).round(6).tolist()


def pair_events(internal: pd.DataFrame) -> pd.DataFrame:
    """One row per (message, undirected pair): columns a, b, ts, how."""
    a = np.minimum(internal["sender"].to_numpy(), internal["recipient"].to_numpy())
    b = np.maximum(internal["sender"].to_numpy(), internal["recipient"].to_numpy())
    ev = pd.DataFrame({"msg": internal["msg"].to_numpy(), "a": a, "b": b})
    ev["ts"] = internal["ts"].to_numpy()
    ev["how"] = internal["how"].to_numpy()
    return ev.drop_duplicates(["msg", "a", "b"]).sort_values(["a", "b", "ts"], kind="stable")


def lognormal_fit(x: np.ndarray) -> dict[str, float]:
    lx = np.log(x[x > 0])
    return {"mu": round(float(lx.mean()), 4), "sigma": round(float(lx.std()), 4)}


def owner_degrees(internal: pd.DataFrame, owners: set[str], year: int = 2001) -> np.ndarray:
    start = pd.Timestamp(f"{year}-01-01", tz="UTC").timestamp()
    yr = internal[(internal["ts"] >= start) & (internal["ts"] < start + 365 * DAY)]
    both = pd.concat(
        [
            yr[["sender", "recipient"]].set_axis(["u", "v"], axis=1),
            yr[["recipient", "sender"]].set_axis(["u", "v"], axis=1),
        ]
    ).drop_duplicates()
    deg = both[both["u"].isin(owners)].groupby("u").size()
    return deg.to_numpy()


KERNEL_NAMES = ["fast", "medium", "slow"]


def _unpack(params: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Branching ratios a (length m) and decays omega (length m, descending).

    a via softmax with the background share, so sum(a) < 1. omega_1 = exp(x) and each
    next omega is the previous one times a sigmoid, so kernels stay ordered fast -> slow.
    """
    z = np.exp(np.concatenate([[0.0], params[:m]]))
    a = (z / z.sum())[1:]
    w = np.empty(m)
    w[0] = math.exp(params[m])
    for k in range(1, m):
        w[k] = w[k - 1] / (1.0 + math.exp(-params[m + k]))
    return a, w


def _hawkes_nll(
    params: np.ndarray, pairs: list[tuple[np.ndarray, np.ndarray]], g: np.ndarray, m: int
) -> float:
    """Negative log-likelihood of a multi-timescale exponential Hawkes process.

    lambda_p(t) = mu_p g(how(t)) + sum_k a_k omega_k sum_{t_j < t} exp(-omega_k (t - t_j)),
    with shared (a_k, omega_k) across pairs and mu_p = (1 - sum a) n_p / T_p
    (stationary approximation; g has mean 1).
    """
    a, w = _unpack(params, m)
    aw = a * w
    total = 0.0
    for t, how in pairs:
        n = len(t)
        span = max(t[-1] - t[0], 1.0)
        mu = (1.0 - a.sum()) * n / span
        base = mu * g[how]
        decay = np.exp(-np.outer(np.diff(t), w))  # (n-1, m)
        acc = np.zeros(m)
        excite = np.zeros(n)
        for k in range(1, n):
            acc = decay[k - 1] * (1.0 + acc)
            excite[k] = float(aw @ acc)
        ll = float(np.log(base + excite).sum())
        rest = (t[-1] - t)[:, None]
        comp = mu * span + float((a * (1.0 - np.exp(-rest * w))).sum())
        total += ll - comp
    return -total


def fit_hawkes(
    ev: pd.DataFrame,
    g: np.ndarray,
    m: int = 3,
    min_events: int = 30,
    max_pairs: int = 300,
    max_events: int = 1000,
    seed: int = 0,
) -> dict[str, object]:
    sizes = ev.groupby(["a", "b"]).size()
    keep = sizes[sizes >= min_events].index
    rng = np.random.default_rng(seed)
    if len(keep) > max_pairs:
        keep = keep[np.sort(rng.choice(len(keep), max_pairs, replace=False))]
    grouped = ev.set_index(["a", "b"]).loc[keep].groupby(level=[0, 1])
    pairs = []
    for _, grp in grouped:
        t = grp["ts"].to_numpy(dtype=float) / DAY
        how = grp["how"].to_numpy()
        pairs.append((t[:max_events] - t[0], how[:max_events]))
    # Start: fast ~ 15 min, medium ~ 8 h, slow ~ 5 days.
    x0 = np.concatenate([np.full(m, -1.5), [math.log(96.0)], np.full(m - 1, -3.0)])
    res = optimize.minimize(
        _hawkes_nll, x0=x0, args=(pairs, g, m), method="Nelder-Mead",
        options={"maxiter": 3000, "xatol": 1e-3, "fatol": 1e-2},
    )  # fmt: skip
    a, w = _unpack(res.x, m)
    return {
        "kernels": [
            {
                "name": KERNEL_NAMES[k],
                "a": round(float(a[k]), 4),
                "omega_per_day": round(float(w[k]), 4),
            }
            for k in range(m)
        ],
        "n_pairs": len(pairs),
        "neg_loglik": round(float(res.fun), 2),
        "converged": bool(res.success),
    }


def owner_daily_volume(internal: pd.DataFrame, owners: set[str], min_days: float = 60) -> float:
    """Median over mailbox owners of distinct internal messages sent or received per day,
    over each owner's own active span."""
    m = internal[["msg", "ts", "sender", "recipient"]]
    who = pd.concat(
        [m[["msg", "ts", "sender"]].set_axis(["msg", "ts", "u"], axis=1),
         m[["msg", "ts", "recipient"]].set_axis(["msg", "ts", "u"], axis=1)]
    )  # fmt: skip
    who = who[who["u"].isin(owners)].drop_duplicates(["msg", "u"])
    agg = who.groupby("u")["ts"].agg(["count", "min", "max"])
    days = (agg["max"] - agg["min"]) / DAY
    vol = agg["count"][days >= min_days] / days[days >= min_days]
    return round(float(vol.median()), 3)


def _sim_gaps(ev: pd.DataFrame, max_pairs: int, seed: int) -> np.ndarray:
    """Within-stream gaps (seconds) from simulated events, sampled like ``pair_gaps``."""
    ev = ev.sort_values(["stream", "t"], kind="stable")
    sizes = ev.groupby("stream").size()
    keep = sizes[sizes >= 2].index.to_numpy()
    if len(keep) > max_pairs:
        keep = np.sort(np.random.default_rng(seed).choice(keep, max_pairs, replace=False))
    ev = ev[ev["stream"].isin(keep)]
    gaps = ev.groupby("stream")["t"].diff().dropna().to_numpy() * DAY
    return gaps[gaps > 0]


def fit_episodes(
    internal: pd.DataFrame,
    fit: dict,
    on_grid: tuple[float, ...] = (2, 7, 14, 30, 60, 90, 180),
    duty_grid: tuple[float, ...] = (0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 1.0),
    n_pairs: int = 4000,
    seed: int = 0,
) -> dict[str, object]:
    """Simulation-based grid fit of pair activity episodes to Enron's within-pair gaps.

    Simulates pairs with the fitted rate distribution, hour-of-week profile and Hawkes
    kernels, for each (mean active-episode length, duty cycle), and keeps the setting with
    the smallest KS distance on log gaps. duty = 1 means no episodes.
    """
    target = np.log(pair_gaps(internal.drop_duplicates(["msg", "sender", "recipient"])))
    days = float(fit["span_days"])
    rates = np.random.default_rng(seed).lognormal(
        fit["pair_rate"]["mu"], fit["pair_rate"]["sigma"], n_pairs
    )
    ar = np.arange(n_pairs)
    streams = bg.Streams(
        a=ar, b=ar + n_pairs, rate=rates, t0=np.zeros(n_pairs), t1=np.full(n_pairs, days),
        kind=np.full(n_pairs, bg.K_WORK), deal=np.full(n_pairs, -1),
    )  # fmt: skip
    profile = bg.Profile(fit["how_profile"], [1.0] * 12, "1999-01-04", int(days))
    no_wl = pd.DataFrame(columns=["pidx", "start", "end", "factor"])
    no_tips = pd.DataFrame(columns=["stream", "start", "end", "rho", "form", "clusters"])
    results = []
    for on in on_grid:
        for duty in duty_grid:
            if duty == 1.0 and on != on_grid[0]:
                continue
            epi = None if duty == 1.0 else {"on_days": on, "duty": duty}
            ev = bg.simulate(
                streams, profile, no_wl, no_tips, fit["hawkes"], 1.0, 0.5, days,
                np.random.default_rng(seed), epi,
            )  # fmt: skip
            k = float(stats.ks_2samp(np.log(_sim_gaps(ev, 5000, seed)), target).statistic)
            results.append((k, on, duty))
    k, on, duty = min(results)
    print("episode grid (ks, on_days, duty), best 5:", sorted(results)[:5])
    return {"on_days": on, "duty": duty, "ks_log_gap_enron": round(k, 4)}


def main() -> int:
    df = load_enron()
    internal = enron_internal(df)
    owners = set(enron_mailbox_owners(df).to_numpy())
    msgs = internal.drop_duplicates("msg")
    g = np.asarray(how_profile(msgs))

    ev = pair_events(internal)
    t0, t1 = np.quantile(ev["ts"], [0.02, 0.98])
    span_days = (t1 - t0) / DAY
    owner_pairs = ev[ev["a"].isin(owners) | ev["b"].isin(owners)]
    rates = owner_pairs.groupby(["a", "b"]).size().to_numpy() / span_days
    deg = owner_degrees(internal, owners)

    fit = {
        "source": "Enron CMU 2015-05-07, internal (@enron.com) email, 1999-01..2002-06",
        "span_days": round(span_days, 1),
        "how_profile": g.tolist(),
        "recipients_pmf": recipients_pmf(internal),
        "pair_rate": lognormal_fit(rates),
        "degree": {**lognormal_fit(deg.astype(float)), "median": float(np.median(deg))},
        "owner_daily_volume": owner_daily_volume(internal, owners),
        "hawkes": fit_hawkes(ev, g),
    }
    fit["episodes"] = fit_episodes(internal, fit)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fit, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in fit.items() if k != "how_profile"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
