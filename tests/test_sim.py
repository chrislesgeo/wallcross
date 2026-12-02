from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wallcross.config import deep_merge, load_config
from wallcross.io.tables import OBSERVED, read_observed
from wallcross.sim.background import apply_intervals
from wallcross.sim.run import simulate_run, write_run

ROOT = Path(__file__).resolve().parents[1]

SMALL = {
    "sim": {"days": 150, "fit_file": str(ROOT / "tests" / "fixtures" / "fit_small.json")},
    "org": {"headcount": 250, "work_degree_median": 12, "contacts_per_person": [3, 8]},
    "deals": {"per_year": 40},
    "tippers": {"share_of_insiders": 0.1, "p_tip": 1.0},
}


def small_cfg(**overrides: dict) -> dict:
    return deep_merge(deep_merge(load_config(ROOT / "configs" / "default.yaml"), SMALL), overrides)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cfg = small_cfg()
    return write_run(simulate_run(cfg, seed=7), cfg, 7, tmp_path_factory.mktemp("sim"))


def _hashes(run: Path) -> dict[str, str]:
    return {
        str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(run.rglob("*.parquet"))
    }


def test_determinism(run_dir: Path, tmp_path: Path) -> None:
    cfg = small_cfg()
    again = write_run(simulate_run(cfg, seed=7), cfg, 7, tmp_path)
    assert _hashes(run_dir) == _hashes(again)


def test_different_seed_differs(run_dir: Path, tmp_path: Path) -> None:
    cfg = small_cfg()
    other = write_run(simulate_run(cfg, seed=8), cfg, 8, tmp_path)
    assert _hashes(run_dir)["emails.parquet"] != _hashes(other)["emails.parquet"]


def test_observed_tables_have_expected_columns(run_dir: Path) -> None:
    obs = read_observed(run_dir)
    for name, cols in OBSERVED.items():
        assert list(obs[name].columns) == cols, name
    assert len(obs["emails"]) > 1000
    assert obs["emails"]["ts"].is_monotonic_increasing


def test_recipients_are_known_addresses(run_dir: Path) -> None:
    obs = read_observed(run_dir)
    wg = pd.read_parquet(run_dir / "truth" / "working_group.parquet")["member"]
    known = set(obs["people"]["person"]) | set(obs["contacts"]["address"]) | set(wg)
    assert set(obs["email_recipients"]["recipient"]) <= known
    assert set(obs["emails"]["sender"]) <= known
    assert set(obs["email_recipients"]["email_id"]) == set(obs["emails"]["email_id"])


def test_logged_crossings_never_before_truth(run_dir: Path) -> None:
    wc = pd.read_parquet(run_dir / "wall_crossings.parquet")
    ex = pd.read_parquet(run_dir / "truth" / "exposures.parquet")
    # Hour resolution floors; never more than an hour early.
    assert (wc["logged_ts"].to_numpy() >= ex["start_ts"].to_numpy() - 3600).all()


def test_tips_are_on_tippers_own_deals(run_dir: Path) -> None:
    tips = pd.read_parquet(run_dir / "truth" / "tips.parquet")
    team = pd.read_parquet(run_dir / "deal_team.parquet")
    assert len(tips) > 0
    merged = tips.merge(team, left_on=["tipper", "deal"], right_on=["person", "deal"])
    assert len(merged) == len(tips)


def _tippee_messages_in_windows(t: dict[str, pd.DataFrame]) -> int:
    tips = t["truth/tips"]
    em = t["emails"].merge(t["email_recipients"], on="email_id")
    total = 0
    for (tipper, tippee), grp in tips.groupby(["tipper", "tippee"]):
        m = ((em["sender"] == tipper) & (em["recipient"] == tippee)) | (
            (em["sender"] == tippee) & (em["recipient"] == tipper)
        )
        ts = em.loc[m, "ts"].to_numpy() / 86400
        cover = np.zeros(len(ts), dtype=bool)
        for s, e in zip(grp["start"], grp["end"], strict=True):
            cover |= (ts >= s) & (ts < e)
        total += int(cover.sum())
    return total


def test_tipping_raises_tippee_contact() -> None:
    """Same seed, so same org, deals and tip windows: rho=6 gives far more tippee
    messages inside tip windows than rho=1."""
    base = {"org": {"personal_on_work_email_share": 1.0}}
    hi = simulate_run(small_cfg(**base, tippers={"rho": 6.0}), seed=3)
    lo = simulate_run(small_cfg(**base, tippers={"rho": 1.0}), seed=3)
    pd.testing.assert_frame_equal(
        hi["truth/tips"].drop(columns="rho"), lo["truth/tips"].drop(columns="rho")
    )
    assert _tippee_messages_in_windows(hi) > 3 * _tippee_messages_in_windows(lo)


def test_apply_intervals_min_and_default() -> None:
    keys = np.array([0, 0, 1, 1, 2])
    t = np.array([1.0, 5.0, 1.0, 5.0, 1.0])
    out = apply_intervals(
        keys, t, np.array([0, 0, 1]), np.array([0.0, 0.5, 4.0]), np.array([2.0, 1.5, 6.0]),
        np.array([0.8, 0.5, 0.7]), np.minimum,
    )  # fmt: skip
    assert np.allclose(out, [0.5, 1.0, 1.0, 0.7, 1.0])
