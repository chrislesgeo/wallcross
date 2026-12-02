"""Simulator entry point: ``python -m wallcross.sim.run --config ... --seed N``.

Writes observable tables to ``data/sim/<run_id>/`` and ground truth to
``data/sim/<run_id>/truth/``. ``run_id`` = first 10 hex chars of the config hash + seed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from wallcross.config import config_hash, load_config
from wallcross.io.tables import write_table
from wallcross.sim import background as bg
from wallcross.sim.deals import Deals, make_deals
from wallcross.sim.org import Org, make_org
from wallcross.sim.records import logged_times, observed_working_group
from wallcross.sim.tippers import Tipping, make_tipping
from wallcross.sim.workload import workload_intervals

SECONDS = 86400.0


def _secs(days: np.ndarray | pd.Series) -> np.ndarray:
    return np.round(np.asarray(days, dtype=float) * SECONDS).astype(np.int64)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_streams(
    cfg: dict[str, Any], org: Org, deals: Deals, idx: dict[str, int]
) -> tuple[bg.Streams, dict[tuple[str, str], int]]:
    """All communicating pairs with their rates and active windows."""
    d = cfg["deals"]
    horizon = float(cfg["sim"]["days"])
    rows: list[tuple[int, int, float, float, float, int, int]] = []
    for a, b, r in org.ties.itertuples(index=False):
        rows.append((idx[a], idx[b], r, 0.0, horizon, bg.K_WORK, -1))
    personal: dict[tuple[str, str], int] = {}
    for c in org.contacts.itertuples(index=False):
        personal[(c.owner, c.contact)] = len(rows)
        rows.append((idx[c.owner], idx[c.contact], c.rate, 0.0, horizon, bg.K_PERSONAL, -1))
    deal_idx = {k: i for i, k in enumerate(deals.deals["deal"])}
    end = dict(zip(deals.deals["deal"], deals.deals["end"], strict=True))
    wg_by_deal = deals.working_group.groupby("deal")["member"].apply(list).to_dict()
    for deal, grp in deals.exposures.groupby("deal", sort=True):
        di, te = deal_idx[deal], end[deal]
        team = grp[grp["role"] == "team"][["person", "start"]].to_numpy()
        crossed = grp[grp["role"] != "team"][["person", "start"]].to_numpy()
        for i in range(len(team)):
            for j in range(i + 1, len(team)):
                s = max(team[i][1], team[j][1])
                rows.append(
                    (idx[team[i][0]], idx[team[j][0]], d["team_pair_rate"], s, te, bg.K_TEAM, di)
                )
            for w in wg_by_deal.get(deal, []):
                rows.append(
                    (idx[team[i][0]], idx[w], d["wg_pair_rate"], team[i][1], te, bg.K_WG, di)
                )
            for p, s in crossed:
                s2 = max(s, team[i][1])
                rows.append(
                    (idx[p], idx[team[i][0]], d["crossed_pair_rate"], s2, te, bg.K_CROSSED, di)
                )
    arr = np.array(rows, dtype=float)
    streams = bg.Streams(
        a=arr[:, 0].astype(int),
        b=arr[:, 1].astype(int),
        rate=arr[:, 2],
        t0=arr[:, 3],
        t1=arr[:, 4],
        kind=arr[:, 5].astype(int),
        deal=arr[:, 6].astype(int),
    )
    return streams, personal


def simulate_run(
    cfg: dict[str, Any], seed: int, fit: dict[str, Any] | None = None
) -> dict[str, pd.DataFrame]:
    """Run the simulator; return {table name: frame}, truth tables prefixed 'truth/'.

    ``fit`` overrides ``sim.fit_file`` (used by the episode fit, which simulates
    candidate settings before the fit file exists)."""
    rng = np.random.default_rng(seed)
    if fit is None:
        fit = json.loads(Path(cfg["sim"]["fit_file"]).read_text(encoding="utf-8"))
    horizon = float(cfg["sim"]["days"])

    org = make_org(cfg, fit, rng)
    deals = make_deals(cfg, org.people, rng)
    tipping: Tipping = make_tipping(cfg, org.people, org.contacts, deals.exposures, rng)
    wl = workload_intervals(cfg, deals.exposures, rng)

    addresses = (
        list(org.people["person"])
        + list(org.contacts["contact"])
        + list(deals.working_group["member"])
    )
    idx = {a: i for i, a in enumerate(addresses)}
    addr = np.array(addresses, dtype=object)
    streams, personal = build_streams(cfg, org, deals, idx)

    wl = wl.assign(pidx=wl["person"].map(idx).to_numpy())
    tips = tipping.tips.copy()
    tips["stream"] = [personal[(a, b)] for a, b in zip(tips["tipper"], tips["tippee"], strict=True)]
    tips["clusters"] = cfg["tippers"]["burst_clusters"]

    pmf = np.asarray(fit["recipients_pmf"], dtype=float)
    mean_k = float((np.arange(1, len(pmf) + 1) * pmf).sum() / pmf.sum())
    profile = bg.Profile(
        fit["how_profile"], cfg["background"]["monthly_profile"], cfg["sim"]["start"], int(horizon)
    )
    ev = bg.simulate(
        streams, profile, wl, tips, fit["hawkes"], mean_k,
        cfg["background"]["reply_prob"], horizon, rng, fit.get("episodes"),
    )  # fmt: skip

    neighbours: list[np.ndarray] = [np.empty(0, dtype=int) for _ in addresses]
    ta, tb = org.ties["a"].map(idx).to_numpy(), org.ties["b"].map(idx).to_numpy()
    for u, nb in pd.Series(np.concatenate([tb, ta])).groupby(np.concatenate([ta, tb])):
        neighbours[int(u)] = nb.to_numpy()
    team_ex = deals.exposures[deals.exposures["role"] == "team"]
    by_deal = team_ex.groupby("deal")["person"].apply(lambda s: s.map(idx).to_numpy()).to_dict()
    teams = [by_deal.get(k, np.empty(0, dtype=int)) for k in deals.deals["deal"]]

    emails, recips, meta = bg.to_emails(
        ev, streams, neighbours, teams, fit["recipients_pmf"],
        cfg["background"]["cc_kind_probs"], rng,
    )  # fmt: skip

    ex = deals.exposures
    logged = logged_times(cfg, ex["start"].to_numpy(), rng)
    dl = deals.deals
    out: dict[str, pd.DataFrame] = {
        "people": org.people,
        "contacts": pd.DataFrame(
            {"address": org.contacts["contact"], "domain": org.contacts["domain"]}
        ),
        "emails": pd.DataFrame(
            {
                "email_id": emails["email_id"],
                "ts": _secs(emails["t"]),
                "sender": addr[emails["sender"]],
            }
        ),
        "email_recipients": pd.DataFrame(
            {
                "email_id": recips["email_id"],
                "recipient": addr[recips["recipient"]],
                "kind": recips["kind"],
            }
        ),
        "deals": pd.DataFrame(
            {
                "deal": dl["deal"],
                "code_name": dl["code_name"],
                "sector": dl["sector"],
                "desk": dl["desk"],
                "mandate_ts": _secs(dl["mandate"]),
                "end_ts": _secs(dl["end"]),
                "outcome": dl["outcome"],
            }
        ),
        "deal_team": ex[ex["role"] == "team"][["deal", "person"]],
        "wall_crossings": pd.DataFrame(
            {
                "deal": ex["deal"],
                "person": ex["person"],
                "role": ex["role"],
                "logged_ts": _secs(logged),
            }
        ),
        "working_group": observed_working_group(cfg, deals.working_group, rng),
        "lists": pd.DataFrame(
            {
                "deal": dl["deal"],
                "list": "watch",
                "from_ts": _secs(dl["mandate"]),
                "to_ts": _secs(dl["end"]),
            }
        ),
        # Ground truth.
        "truth/deals": dl,
        "truth/exposures": ex.assign(start_ts=_secs(ex["start"]), end_ts=_secs(ex["end"])),
        "truth/working_group": deals.working_group,
        "truth/contacts": org.contacts,
        "truth/ties": org.ties,
        "truth/workload": wl.drop(columns="pidx"),
        "truth/tippers": tipping.tippers,
        "truth/tips": tipping.tips,
        "truth/email_meta": meta,
    }
    return out


def write_run(tables: dict[str, pd.DataFrame], cfg: dict[str, Any], seed: int, out: Path) -> Path:
    h = config_hash(cfg)
    run_dir = out / f"{h[:10]}-s{seed}"
    for name, df in tables.items():
        write_table(df, run_dir / f"{name}.parquet")
    manifest = {"config": cfg, "config_hash": h, "seed": seed, "git_commit": _git_commit()}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return run_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the simulated bank.")
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", default="data/sim")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    tables = simulate_run(cfg, args.seed)
    run_dir = write_run(tables, cfg, args.seed, Path(args.out))
    n_e, n_t = len(tables["emails"]), len(tables["truth/tips"])
    print(f"{run_dir}: {n_e} emails, {len(tables['deals'])} deals, {n_t} tip windows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
