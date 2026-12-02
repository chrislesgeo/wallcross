"""Realism gates (CLAUDE.md §4).

Gate 1: degree and within-pair inter-email-time distributions vs Enron (the FITTING corpus)
        and SNAP email-Eu-core-temporal (HELD OUT, never used for fitting). KS statistics
        on log scale; degrees are divided by their median first, so the test compares
        shape, not the size of the institution.
Gate 2: deals per private-side banker per year, and deals tipped per tipper.
Gate 3: keyword baseline not near perfect. Needs deal content: n/a until Milestone 4.

Usage: ``python -m wallcross.eval.realism --run data/sim/<run_id>``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from wallcross.sim.reference import (
    enron_internal,
    enron_mailbox_owners,
    load_enron,
    load_eucore,
    pair_gaps,
)

YEAR_S = 365 * 86400


def one_year_degree(edges: pd.DataFrame, nodes: set | None = None) -> np.ndarray:
    """Distinct undirected correspondents per node in the first 365 days of ``edges``.

    ``edges`` has sender, recipient, ts (seconds). ``nodes`` restricts whose degree is
    reported (e.g. Enron mailbox owners, whose ego networks are complete).
    """
    t0 = edges["ts"].min()
    yr = edges[edges["ts"] < t0 + YEAR_S]
    u = np.concatenate([yr["sender"].to_numpy(), yr["recipient"].to_numpy()])
    v = np.concatenate([yr["recipient"].to_numpy(), yr["sender"].to_numpy()])
    both = pd.DataFrame({"u": u, "v": v}).drop_duplicates()
    if nodes is not None:
        both = both[both["u"].isin(nodes)]
    return both.groupby("u").size().to_numpy()


def ks(x: np.ndarray, y: np.ndarray) -> float:
    return float(stats.ks_2samp(x, y).statistic)


def sim_internal_edges(run: Path) -> pd.DataFrame:
    """Staff-to-staff edges of a simulated run."""
    people = set(pd.read_parquet(run / "people.parquet")["person"])
    em = pd.read_parquet(run / "emails.parquet")
    rc = pd.read_parquet(run / "email_recipients.parquet")
    e = rc.merge(em, on="email_id")
    e = e[e["sender"].isin(people) & e["recipient"].isin(people)]
    return e[["sender", "recipient", "ts"]]


def reference_samples() -> dict[str, dict[str, np.ndarray]]:
    enron = load_enron()
    owners = set(enron_mailbox_owners(enron).to_numpy())
    internal = enron_internal(enron)
    # One busy year of Enron (2001), matching the one-year window used for the sim.
    y0 = pd.Timestamp("2001-01-01", tz="UTC").timestamp()
    enron_year = internal[(internal["ts"] >= y0) & (internal["ts"] < y0 + YEAR_S)]
    eu = load_eucore()
    return {
        "enron": {
            "degree": one_year_degree(enron_year, owners),
            "gaps": pair_gaps(internal.drop_duplicates(["msg", "sender", "recipient"])),
        },
        "eucore": {"degree": one_year_degree(eu), "gaps": pair_gaps(eu)},
    }


def gate1(sim_edges: pd.DataFrame, refs: dict[str, dict[str, np.ndarray]], ks_max: float) -> dict:
    deg = one_year_degree(sim_edges)
    gaps = pair_gaps(sim_edges)
    out: dict[str, Any] = {
        "sim": {
            "degree_median": float(np.median(deg)),
            "gap_median_hours": float(np.median(gaps) / 3600),
        }
    }
    passed = True
    for name, ref in refs.items():
        k_deg = ks(np.log(deg / np.median(deg)), np.log(ref["degree"] / np.median(ref["degree"])))
        k_gap = ks(np.log(gaps), np.log(ref["gaps"]))
        out[name] = {
            "ks_degree_shape": round(k_deg, 4),
            "ks_log_gap": round(k_gap, 4),
            "degree_median": float(np.median(ref["degree"])),
            "gap_median_hours": float(np.median(ref["gaps"]) / 3600),
        }
        passed &= k_deg <= ks_max and k_gap <= ks_max
    out["pass"] = bool(passed)
    out["_samples"] = {"sim": {"degree": deg, "gaps": gaps}, **refs}
    return out


def gate2(run: Path, cfg: dict[str, Any]) -> dict:
    people = pd.read_parquet(run / "people.parquet")
    team = pd.read_parquet(run / "deal_team.parquet")
    tips = pd.read_parquet(run / "truth" / "tips.parquet")
    years = cfg["sim"]["days"] / 365.0
    priv = people[people["side"] == "private"]["person"]
    per_banker = team.groupby("person").size().reindex(priv, fill_value=0) / years
    lo, hi = cfg["realism"]["deals_per_banker_year"]
    tipped = tips.drop_duplicates(["tipper", "deal"]).groupby("tipper").size()
    return {
        "deals_per_banker_year_mean": round(float(per_banker.mean()), 2),
        "deals_per_banker_year_p10_p90": [
            round(float(q), 2) for q in per_banker.quantile([0.1, 0.9])
        ],
        "deals_tipped_per_tipper": {
            "n_tippers": int(len(tipped)),
            "median": float(tipped.median()) if len(tipped) else 0.0,
            "max": int(tipped.max()) if len(tipped) else 0,
        },
        "pass": bool(lo <= per_banker.mean() <= hi),
    }


def plot_gate1(samples: dict[str, dict[str, np.ndarray]], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, s in samples.items():
        for ax, key in zip(axes, ("degree", "gaps"), strict=True):
            x = s[key] / np.median(s[key]) if key == "degree" else s[key] / 3600
            x = np.sort(x)
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=name)
    axes[0].set(
        xscale="log", xlabel="one-year degree / median", ylabel="ECDF", title="Degree shape"
    )
    axes[1].set(xscale="log", xlabel="hours between messages in a pair", title="Inter-email time")
    for ax in axes:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Realism gates for one simulated run.")
    p.add_argument("--run", required=True)
    p.add_argument("--out", default="results/realism")
    args = p.parse_args(argv)
    run = Path(args.run)
    cfg = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["config"]
    g1 = gate1(sim_internal_edges(run), reference_samples(), cfg["realism"]["ks_max"])
    samples = g1.pop("_samples")
    report = {
        "gate1": g1,
        "gate2": gate2(run, cfg),
        "gate3": "n/a until Milestone 4 (no deal content)",
    }
    out = Path(args.out) / run.name
    out.mkdir(parents=True, exist_ok=True)
    plot_gate1(samples, out / "gate1.png")
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
