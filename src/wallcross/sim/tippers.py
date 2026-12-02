"""Tippers (v0: light-up only).

A small share of private-side staff tip 1-2 of their own personal contacts. On each deal
they are staffed on, they tip with probability ``p_tip``. While tipping, contact with the
tippee changes by one of two forms:

- ``multiplicative``: the pair's message rate is multiplied by rho for the whole window;
- ``burst`` (deliberately unlike the detector's model): a few extra message clusters early
  in the window, no change to the base rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Tipping:
    tippers: pd.DataFrame  # tipper, tippee, ctype
    tips: pd.DataFrame  # tipper, tippee, deal, start, end, form, rho


def make_tipping(
    cfg: dict[str, Any],
    people: pd.DataFrame,
    contacts: pd.DataFrame,
    exposures: pd.DataFrame,
    rng: np.random.Generator,
) -> Tipping:
    t = cfg["tippers"]
    team = exposures[exposures["role"] == "team"]
    eligible = np.sort(team["person"].unique())
    n_priv = int((people["side"] == "private").sum())
    n_tippers = min(len(eligible), int(round(t["share_of_insiders"] * n_priv)))
    if t["share_of_insiders"] > 0:
        n_tippers = max(n_tippers, 1)
    chosen = rng.choice(eligible, size=n_tippers, replace=False) if n_tippers else []

    tipper_rows, tip_rows = [], []
    lo, hi = t["tippees_per_tipper"]
    for p in sorted(chosen):
        own = contacts[contacts["owner"] == p]
        k = min(int(rng.integers(lo, hi + 1)), len(own))
        picks = own.iloc[np.sort(rng.choice(len(own), size=k, replace=False))]
        for _, c in picks.iterrows():
            tipper_rows.append((p, c["contact"], c["ctype"]))
        for _, e in team[team["person"] == p].sort_values("start").iterrows():
            if rng.random() >= t["p_tip"]:
                continue
            for _, c in picks.iterrows():
                tip_rows.append(
                    (p, c["contact"], e["deal"], e["start"], e["end"], t["effect_form"], t["rho"])
                )
    return Tipping(
        tippers=pd.DataFrame(tipper_rows, columns=["tipper", "tippee", "ctype"]),
        tips=pd.DataFrame(
            tip_rows, columns=["tipper", "tippee", "deal", "start", "end", "form", "rho"]
        ),
    )
