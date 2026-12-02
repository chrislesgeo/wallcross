"""Experiment entry point: ``python -m wallcross.eval.run --exp N --config ...``.

Not implemented until Milestone 2.
"""

from __future__ import annotations

import argparse
import sys

from wallcross.config import config_hash, load_config


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run an experiment (CLAUDE.md §5).")
    p.add_argument("--exp", type=int, required=True, choices=range(1, 9))
    p.add_argument("--config", required=True)
    p.add_argument("--out", default="results")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    print(f"exp {args.exp} config {args.config} hash={config_hash(cfg)[:12]}")
    print("Experiments not implemented yet (Milestone 2).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
