"""Control-room records as detectors see them: logged (possibly late, rounded) crossing
times, possibly incomplete working-group lists. Truth keeps the real times."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

RESOLUTION_DAYS = {"hour": 1 / 24, "day": 1.0}


def logged_times(
    cfg: dict[str, Any], true_start: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    r = cfg["records"]
    delay = (
        rng.exponential(r["log_delay_days"], size=len(true_start))
        if r["log_delay_days"] > 0
        else np.zeros(len(true_start))
    )
    res = RESOLUTION_DAYS[r["crossing_time_resolution"]]
    return np.floor((true_start + delay) / res) * res


def observed_working_group(
    cfg: dict[str, Any], wg: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    keep = rng.random(len(wg)) >= cfg["records"]["working_group_missing_share"]
    return wg[keep].reset_index(drop=True)
