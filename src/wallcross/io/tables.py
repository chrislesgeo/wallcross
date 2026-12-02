"""Parquet tables for one simulated run.

Observable tables (what a bank's compliance team could see) live in the run folder.
Ground truth lives in ``truth/`` and is written by the simulator only. Detectors read
runs through :func:`read_observed`, which never opens ``truth/``.

Timestamps are int64 seconds from the simulation start (a Monday, 00:00).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

OBSERVED = {
    "people": ["person", "side", "desk", "sector", "seniority"],
    "contacts": ["address", "domain"],
    "emails": ["email_id", "ts", "sender"],
    "email_recipients": ["email_id", "recipient", "kind"],
    "deals": ["deal", "code_name", "sector", "desk", "mandate_ts", "end_ts", "outcome"],
    "deal_team": ["deal", "person"],
    "wall_crossings": ["deal", "person", "role", "logged_ts"],
    "working_group": ["deal", "member", "wtype"],
    "lists": ["deal", "list", "from_ts", "to_ts"],
}


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index(drop=True).to_parquet(path, index=False, compression="zstd")


def read_observed(run_dir: str | Path) -> dict[str, pd.DataFrame]:
    run_dir = Path(run_dir)
    return {name: pd.read_parquet(run_dir / f"{name}.parquet") for name in OBSERVED}
