"""Workload: while exposed to a deal, a person's non-deal email falls by a person-and-deal
specific amount. The drop is larger for juniors (``seniority_gradient``): a deliberate
departure from "teammates share one shock", so the teammate control (B5) is strained."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Analysts +1 ... MDs -1: drop is scaled by (1 + gradient * position).
SENIORITY_POSITION = {"analyst": 1.0, "associate": 1 / 3, "vp": -1 / 3, "md": -1.0}


def workload_intervals(
    cfg: dict[str, Any], exposures: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Return person, deal, start, end, factor (multiplier on non-deal email, in (0, 1])."""
    w = cfg["workload"]
    pos = exposures["seniority"].map(SENIORITY_POSITION).fillna(0.0).to_numpy()
    mean = w["mean_drop"] * (1.0 + w["seniority_gradient"] * pos)
    drop = np.clip(mean + w["spread"] * rng.standard_normal(len(exposures)), 0.0, 0.95)
    out = exposures[["person", "deal", "start", "end"]].copy()
    out["factor"] = 1.0 - drop
    return out.reset_index(drop=True)
