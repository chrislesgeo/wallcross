"""Detectors never see ground truth (CLAUDE.md §10).

Nothing under ``src/wallcross/detect/`` may import from ``wallcross.sim`` or
reference the ``truth`` directory.
"""

from __future__ import annotations

import ast
from pathlib import Path

DETECT_DIR = Path(__file__).resolve().parents[1] / "src" / "wallcross" / "detect"


def violations(source: str) -> list[str]:
    """Return human-readable violations found in one module's source."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "wallcross.sim" or alias.name.startswith("wallcross.sim."):
                    found.append(f"line {node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            absolute = mod == "wallcross.sim" or mod.startswith("wallcross.sim.")
            # Relative imports from detect/** that climb to the package root then into sim.
            relative = node.level > 0 and (mod == "sim" or mod.startswith("sim."))
            imports_sim_name = node.module == "wallcross" and any(
                a.name == "sim" for a in node.names
            )
            if absolute or relative or imports_sim_name:
                found.append(f"line {node.lineno}: from {'.' * node.level}{mod} import ...")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "truth" in node.value.lower()
        ):
            found.append(f"line {node.lineno}: string mentions 'truth'")
    return found


def test_detect_does_not_touch_sim_or_truth() -> None:
    problems = {
        str(p.relative_to(DETECT_DIR)): v
        for p in DETECT_DIR.rglob("*.py")
        if (v := violations(p.read_text(encoding="utf-8")))
    }
    assert not problems, f"detect/ breaks truth isolation: {problems}"


def test_checker_catches_bad_code() -> None:
    assert violations("import wallcross.sim.run")
    assert violations("from wallcross.sim import tippers")
    assert violations("from wallcross import sim")
    assert violations("from ...sim.run import main")
    assert violations("p = 'data/sim/x/truth/tippers.parquet'")
    assert not violations("from wallcross.io import schemas\nimport numpy as np")
