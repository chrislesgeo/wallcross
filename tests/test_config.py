from __future__ import annotations

from pathlib import Path

from wallcross.config import config_hash, deep_merge, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_default_loads_with_core_sections() -> None:
    cfg = load_config(CONFIGS / "default.yaml")
    for section in ("org", "deals", "workload", "tippers", "records", "part1", "fdr"):
        assert section in cfg


def test_null_scenario_overlays_default() -> None:
    default = load_config(CONFIGS / "default.yaml")
    null = load_config(CONFIGS / "scenarios" / "null.yaml")
    assert null["tippers"]["share_of_insiders"] == 0.0
    assert null["tippers"]["rho"] == default["tippers"]["rho"]
    assert "extends" not in null


def test_hash_ignores_key_order() -> None:
    assert config_hash({"a": 1, "b": {"c": 2, "d": 3}}) == config_hash(
        {"b": {"d": 3, "c": 2}, "a": 1}
    )
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_deep_merge_does_not_mutate() -> None:
    base = {"x": {"y": 1, "z": 2}}
    out = deep_merge(base, {"x": {"y": 9}})
    assert out == {"x": {"y": 9, "z": 2}}
    assert base == {"x": {"y": 1, "z": 2}}
