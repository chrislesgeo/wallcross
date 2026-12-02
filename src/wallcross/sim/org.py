"""Simulated bank: staff, work ties and personal outside contacts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

SENIORITY = ["analyst", "associate", "vp", "md"]
CONTACT_TYPES = ["family", "friend", "business"]


@dataclass
class Org:
    people: pd.DataFrame  # person, side, desk, sector, seniority
    ties: pd.DataFrame  # a, b, rate (total messages/day, before workload)
    contacts: pd.DataFrame  # owner, contact, ctype, finance, sector, domain, rate


def _choice_from_shares(rng: np.random.Generator, shares: dict[str, float], n: int) -> np.ndarray:
    keys = list(shares)
    p = np.array([shares[k] for k in keys], dtype=float)
    return np.array(keys)[rng.choice(len(keys), size=n, p=p / p.sum())]


def make_people(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    o = cfg["org"]
    n = int(o["headcount"])
    side = _choice_from_shares(rng, o["side_shares"], n)
    desk = np.empty(n, dtype=object)
    for s, shares in o["desks"].items():
        m = side == s
        desk[m] = _choice_from_shares(rng, shares, int(m.sum()))
    sectors = np.array(o["sectors"])
    sector = sectors[rng.integers(len(sectors), size=n)].astype(object)
    sector[side == "above"] = None
    seniority = _choice_from_shares(rng, o["seniority_shares"], n)
    return pd.DataFrame(
        {
            "person": [f"s{i:04d}" for i in range(n)],
            "side": side,
            "desk": desk,
            "sector": sector,
            "seniority": seniority,
        }
    )


MAX_DEGREE_SHARE = 0.5  # nobody has work ties with more than half the bank
Z99 = 2.326  # 99th percentile of the standard normal


def work_degree_median(cfg: dict[str, Any], fit: dict[str, Any]) -> tuple[float, float]:
    """Median work ties per person, and a multiplier on Enron's fitted pair rates.

    ``auto`` meets two Enron targets in priority order:
    1. degree SHAPE: the median is capped so the Enron-shaped lognormal degree tail
       (99th percentile) fits inside the bank without truncation;
    2. VOLUME: the median person's expected volume (degree x mean pair rate) equals Enron
       mailbox owners' median daily internal volume. Volume the capped degree cannot carry
       comes from a uniform multiplier on pair rates.
    A numeric ``work_degree_median`` uses fitted rates unchanged. ``rate_scale`` multiplies
    on top in both cases.
    """
    o = cfg["org"]
    if o["work_degree_median"] != "auto":
        return float(o["work_degree_median"]), 1.0
    pr = fit["pair_rate"]
    mean_rate = float(np.exp(pr["mu"] + pr["sigma"] ** 2 / 2))
    d_volume = fit["owner_daily_volume"] / mean_rate
    d_max = MAX_DEGREE_SHARE * o["headcount"] / np.exp(Z99 * fit["degree"]["sigma"])
    d = min(d_volume, d_max)
    return float(d), float(d_volume / d)


def make_ties(
    cfg: dict[str, Any], fit: dict[str, Any], people: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Undirected work ties: heavy-tailed degrees, desk/side/sector homophily."""
    o = cfg["org"]
    n = len(people)
    sigma = float(fit["degree"]["sigma"])
    d_median, rate_mult = work_degree_median(cfg, fit)
    k = rng.lognormal(np.log(d_median), sigma, size=n)
    k = np.clip(np.round(k), 2, int(MAX_DEGREE_SHARE * n)).astype(int)
    desk = people["desk"].to_numpy()
    side = people["side"].to_numpy()
    sector = people["sector"].to_numpy()
    mix = o["tie_mixing"]
    cats = list(mix)
    cat_p = np.array([mix[c] for c in cats], dtype=float)
    cat_p /= cat_p.sum()
    edges: set[tuple[int, int]] = set()
    idx = np.arange(n)
    for i in range(n):
        n_new = max(1, k[i] // 2)  # each tie has two ends
        counts = rng.multinomial(n_new, cat_p)
        same_sector = (sector == sector[i]) & (sector[i] is not None)
        base_w = k * np.where(same_sector, o["same_sector_boost"], 1.0)
        carry = 0  # picks a small pool could not supply spill over to the next category
        for cat, c in zip(cats, counts, strict=True):
            c = int(c) + carry
            carry = 0
            if c == 0:
                continue
            if cat == "same_desk":
                pool = desk == desk[i]
            elif cat == "same_side":
                pool = side == side[i]
            else:
                pool = np.ones(n, dtype=bool)
            pool[i] = False
            cand = idx[pool]
            if len(cand) == 0:
                carry = c
                continue
            w = base_w[cand]
            pick = rng.choice(cand, size=min(c, len(cand)), replace=False, p=w / w.sum())
            carry = c - len(pick)
            for j in pick:
                edges.add((min(i, int(j)), max(i, int(j))))
    arr = np.array(sorted(edges), dtype=int)
    pr = fit["pair_rate"]
    rate = rng.lognormal(pr["mu"], pr["sigma"], size=len(arr))
    rate *= rate_mult * cfg["background"]["rate_scale"]
    persons = people["person"].to_numpy()
    return pd.DataFrame({"a": persons[arr[:, 0]], "b": persons[arr[:, 1]], "rate": rate})


def make_contacts(
    cfg: dict[str, Any], people: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Personal outside contacts. Types follow the Ahern (2017) tippee mix, normalised,
    so a uniform draw of tippees from contacts reproduces that mix."""
    o = cfg["org"]
    lo, hi = o["contacts_per_person"]
    n_c = rng.integers(lo, hi + 1, size=len(people))
    owner = np.repeat(people["person"].to_numpy(), n_c)
    owner_sector = np.repeat(people["sector"].to_numpy(), n_c)
    total = int(n_c.sum())
    mix = cfg["tippers"]["tippee_mix"]
    ctype = _choice_from_shares(rng, {t: mix[t] for t in CONTACT_TYPES}, total)
    p_fin = np.select(
        [ctype == "business", ctype == "friend"], [1.0, o["finance_contact_share"]], 0.05
    )
    finance = rng.random(total) < p_fin
    sectors = np.array(o["sectors"])
    rand_sector = sectors[rng.integers(len(sectors), size=total)]
    keep_own = (rng.random(total) < o["same_sector_finance_share"]) & pd.notna(owner_sector)
    sector = np.where(finance, np.where(keep_own, owner_sector, rand_sector), None)
    rate = rng.lognormal(np.log(o["personal_rate_median"]), 1.0, size=total)
    rate *= o["personal_on_work_email_share"]
    return pd.DataFrame(
        {
            "owner": owner,
            "contact": [f"x{i:05d}" for i in range(total)],
            "ctype": ctype,
            "finance": finance,
            "sector": sector,
            "domain": np.where(finance, "finance", "webmail"),
            "rate": rate,
        }
    )


def make_org(cfg: dict[str, Any], fit: dict[str, Any], rng: np.random.Generator) -> Org:
    people = make_people(cfg, rng)
    ties = make_ties(cfg, fit, people, rng)
    contacts = make_contacts(cfg, people, rng)
    return Org(people=people, ties=ties, contacts=contacts)
