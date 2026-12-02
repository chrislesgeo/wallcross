"""Deals: arrival, phases, sector staffing, wall-crossings and working groups.

All times are in days from ``sim.start``. ``exposures`` holds TRUE exposure start/end;
``records.py`` turns starts into logged timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

CODE_WORDS = (
    "aster",
    "birch",
    "cedar",
    "delta",
    "ember",
    "falcon",
    "garnet",
    "harbor",
    "iris",
    "juniper",
    "kestrel",
    "lumen",
    "maple",
    "nimbus",
    "onyx",
    "pine",
    "quartz",
    "raven",
    "sable",
    "tundra",
    "umber",
    "vale",
    "willow",
    "yarrow",
    "zephyr",
)


@dataclass
class Deals:
    deals: pd.DataFrame  # deal, code_name, sector, desk, mandate, diligence, signing, end, outcome
    exposures: pd.DataFrame  # deal, person, role (team|public|committee), seniority, start, end
    working_group: pd.DataFrame  # deal, member, wtype (client|counsel)


def _phase(rng: np.random.Generator, median: float) -> float:
    return float(rng.lognormal(np.log(median), 0.4))


def _pick(
    rng: np.random.Generator, pool: np.ndarray, busy: dict[str, list[float]], t: float, cap: int
) -> str | None:
    free = [p for p in pool if sum(e > t for e in busy.get(p, [])) < cap]
    if not free:
        return None
    return str(free[rng.integers(len(free))])


def _staff_team(
    cfg: dict[str, Any],
    rng: np.random.Generator,
    people: pd.DataFrame,
    sector: str,
    desk: str,
    t: float,
    busy: dict[str, list[float]],
) -> list[str]:
    d = cfg["deals"]
    lo, hi = d["team_size"]
    size = int(rng.integers(lo, hi + 1))
    priv = people[people["side"] == "private"]
    wanted = ["md", "vp"] + [str(rng.choice(["associate", "analyst"])) for _ in range(size - 2)]
    team: list[str] = []
    for sen in wanted:
        same_desk = rng.random() < d["same_desk_share"]
        tiers = []
        base = priv[(priv["sector"] == sector) & ~priv["person"].isin(team)]
        if same_desk:
            tiers.append(base[(base["desk"] == desk) & (base["seniority"] == sen)])
        tiers += [
            base[base["seniority"] == sen],
            base,
            priv[~priv["person"].isin(team)],
        ]
        for tier in tiers:
            p = _pick(rng, tier["person"].to_numpy(), busy, t, d["max_concurrent"])
            if p is not None:
                team.append(p)
                break
    return team


def make_deals(cfg: dict[str, Any], people: pd.DataFrame, rng: np.random.Generator) -> Deals:
    d = cfg["deals"]
    horizon = float(cfg["sim"]["days"])
    n = int(rng.poisson(d["per_year"] * horizon / 365.0))
    arrivals = np.sort(rng.uniform(0, horizon, size=n))
    sectors = list(cfg["org"]["sectors"])
    sw = d.get("sector_weights") or {s: 1.0 for s in sectors}
    sp = np.array([sw[s] for s in sectors], dtype=float)
    desks = list(d["desk_weights"])
    dp = np.array([d["desk_weights"][k] for k in desks], dtype=float)
    seniority = dict(zip(people["person"], people["seniority"], strict=True))
    public = people[(people["side"] == "public") & people["desk"].isin(["research", "sales"])]
    committee = people[people["desk"] == "credit_committee"]["person"].to_numpy()

    busy: dict[str, list[float]] = {}
    deal_rows, exp_rows, wg_rows = [], [], []
    for k, t0 in enumerate(arrivals):
        sector = sectors[rng.choice(len(sectors), p=sp / sp.sum())]
        desk = desks[rng.choice(len(desks), p=dp / dp.sum())]
        dil = t0 + _phase(rng, d["phase_days"]["mandate"])
        sign = dil + _phase(rng, d["phase_days"]["diligence"])
        dropped = rng.random() < d["drop_probability"]
        if dropped:
            end, outcome = float(rng.uniform(dil, sign)), "dropped"
        else:
            end = sign + _phase(rng, d["phase_days"]["signing_to_announce"])
            outcome = "announced"
        deal = f"d{k:04d}"
        code = f"Project {CODE_WORDS[k % len(CODE_WORDS)].title()} {k // len(CODE_WORDS) + 1}"
        deal_rows.append((deal, code, sector, desk, t0, dil, sign, end, outcome))

        team = _staff_team(cfg, rng, people, sector, desk, t0, busy)
        jlo, jhi = d["junior_join_delay_days"]
        for p in team:
            senior = seniority[p] in ("md", "vp")
            start = t0 if senior else t0 + float(rng.uniform(jlo, jhi))
            start = min(start, end - 0.5)
            busy.setdefault(p, []).append(end)
            exp_rows.append((deal, p, "team", seniority[p], start, end))

        # Public-side wall-crossings mid-diligence (same-sector research/sales).
        pool = public[public["sector"] == sector]["person"].to_numpy()
        n_pub = min(int(rng.poisson(d["public_crossings_mean"])), len(pool))
        if n_pub and end > dil:
            for p in rng.choice(pool, size=n_pub, replace=False):
                start = float(rng.uniform(dil, min(sign, end)))
                exp_rows.append((deal, str(p), "public", seniority[str(p)], start, end))
        # Credit committee for debt deals, near signing.
        if desk in ("dcm", "levfin") and not dropped and len(committee):
            clo, chi = d["committee_crossings"]
            n_com = min(int(rng.integers(clo, chi + 1)), len(committee))
            for p in rng.choice(committee, size=n_com, replace=False):
                start = float(max(dil, sign - rng.uniform(3, 10)))
                exp_rows.append((deal, str(p), "committee", seniority[str(p)], start, end))

        for wtype, (lo, hi) in d["working_group_size"].items():
            for j in range(int(rng.integers(lo, hi + 1))):
                wg_rows.append((deal, f"w{k:04d}{wtype[:2]}{j}", wtype))

    deals = pd.DataFrame(
        deal_rows,
        columns=[
            "deal", "code_name", "sector", "desk", "mandate", "diligence", "signing", "end",
            "outcome",
        ],
    )  # fmt: skip
    exposures = pd.DataFrame(
        exp_rows, columns=["deal", "person", "role", "seniority", "start", "end"]
    )
    wg = pd.DataFrame(wg_rows, columns=["deal", "member", "wtype"])
    return Deals(deals=deals, exposures=exposures, working_group=wg)
