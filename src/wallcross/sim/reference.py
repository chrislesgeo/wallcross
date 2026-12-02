"""Public reference corpora used to fit and validate the simulator.

- Enron (CMU, 2015-05-07 release): used to FIT background email timing.
- SNAP email-Eu-core-temporal: HELD OUT, used only by the realism gates.
- KONECT manufacturing-company emails (Michalski et al. 2011): SEALED final check. Used
  only by ``python -m wallcross.eval.realism --final``; every look is logged.

Raw files live in ``data/raw/`` (gitignored). Only aggregate fitted statistics
are ever committed. Download with::

    python -m wallcross.sim.reference --fetch --parse
"""

from __future__ import annotations

import argparse
import email.utils
import gzip
import hashlib
import tarfile
import urllib.request
from email.parser import BytesHeaderParser
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
ENRON_URL = "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz"
EUCORE_URL = "https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz"
ENRON_TAR = RAW / "enron_mail_20150507.tar.gz"
EUCORE_TXT = RAW / "email-Eu-core-temporal.txt.gz"
ENRON_EDGES = RAW / "enron_edges.parquet"
MANUF_URL = "http://konect.cc/files/download.tsv.radoslaw_email.tar.bz2"
MANUF_TAR = RAW / "radoslaw_email.tar.bz2"

# Enron headers contain many bogus dates; keep the period the corpus actually covers.
ENRON_START = pd.Timestamp("1999-01-01", tz="UTC").timestamp()
ENRON_END = pd.Timestamp("2002-07-01", tz="UTC").timestamp()


def fetch(raw: Path = RAW) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for url, dest in ((EUCORE_URL, EUCORE_TXT), (ENRON_URL, ENRON_TAR), (MANUF_URL, MANUF_TAR)):
        if not dest.exists():
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, dest)


def _addresses(value: str | None) -> list[str]:
    if not value:
        return []
    return sorted({a.lower().strip() for _, a in email.utils.getaddresses([value]) if "@" in a})


def parse_enron(tar_path: Path = ENRON_TAR, out: Path = ENRON_EDGES) -> pd.DataFrame:
    """Stream the Enron tarball into one row per (message, recipient) edge.

    Columns: msg, ts (UTC epoch seconds), how (sender-local hour of week, Monday 00h = 0),
    sender, recipient, kind (to/cc/bcc), mailbox (maildir owner folder).
    Duplicate copies of one message (same date, sender, recipients, subject) are dropped.
    """
    parser = BytesHeaderParser()
    seen: set[bytes] = set()
    rows: list[tuple] = []
    msg_id = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            parts = member.name.split("/")
            if len(parts) < 3 or parts[0] != "maildir":
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            h = parser.parse(f)
            parsed = email.utils.parsedate_tz(h.get("Date", ""))
            if parsed is None:
                continue
            ts = email.utils.mktime_tz(parsed)
            if not ENRON_START <= ts < ENRON_END:
                continue
            sender = _addresses(h.get("From"))
            if not sender:
                continue
            recips = {
                "to": _addresses(h.get("To")),
                "cc": _addresses(h.get("Cc")),
                "bcc": _addresses(h.get("Bcc")),
            }
            # Enron exports copy Cc into Bcc; keep each recipient once, first kind wins.
            key = hashlib.blake2b(
                repr((ts, sender[0], recips["to"], recips["cc"], h.get("Subject", ""))).encode(),
                digest_size=12,
            ).digest()
            if key in seen:
                continue
            seen.add(key)
            # Local hour of week from the header's own (sender-local) wall clock.
            wday = pd.Timestamp(year=parsed[0], month=parsed[1], day=parsed[2]).day_of_week
            how = wday * 24 + parsed[3]
            done: set[str] = set()
            for kind in ("to", "cc", "bcc"):
                for r in recips[kind]:
                    if r in done or r == sender[0]:
                        continue
                    done.add(r)
                    rows.append((msg_id, ts, how, sender[0], r, kind, parts[1]))
            msg_id += 1
    df = pd.DataFrame(rows, columns=["msg", "ts", "how", "sender", "recipient", "kind", "mailbox"])
    df.to_parquet(out, index=False)
    print(f"enron: {msg_id} messages, {len(df)} edges -> {out}")
    return df


def load_enron(path: Path = ENRON_EDGES) -> pd.DataFrame:
    return pd.read_parquet(path)


def enron_internal(df: pd.DataFrame) -> pd.DataFrame:
    """Edges where both ends are @enron.com addresses."""
    m = df["sender"].str.endswith("@enron.com") & df["recipient"].str.endswith("@enron.com")
    return df[m]


def enron_mailbox_owners(df: pd.DataFrame) -> pd.Series:
    """Map maildir folder -> owner address (the most frequent sender in that folder).

    Mailbox owners are the only people whose ego networks Enron records fully.
    """
    sent = df.drop_duplicates("msg")[["mailbox", "sender"]]
    sent = sent[sent["sender"].str.endswith("@enron.com")]
    return sent.groupby("mailbox")["sender"].agg(lambda s: s.value_counts().index[0])


def load_eucore(path: Path = EUCORE_TXT) -> pd.DataFrame:
    """SNAP email-Eu-core-temporal: columns sender, recipient, ts (seconds from start)."""
    with gzip.open(path, "rt") as f:
        arr = np.loadtxt(f, dtype=np.int64)
    df = pd.DataFrame(arr, columns=["sender", "recipient", "ts"])
    return df[df["sender"] != df["recipient"]].reset_index(drop=True)


def load_manufacturing(path: Path = MANUF_TAR) -> pd.DataFrame:
    """KONECT radoslaw_email: columns sender, recipient, ts (Unix seconds). SEALED."""
    with tarfile.open(path, "r:bz2") as tar:
        f = tar.extractfile("radoslaw_email/out.radoslaw_email_email")
        assert f is not None
        arr = np.loadtxt(f, comments="%", dtype=np.int64)
    df = pd.DataFrame({"sender": arr[:, 0], "recipient": arr[:, 1], "ts": arr[:, 3]})
    return df[df["sender"] != df["recipient"]].reset_index(drop=True)


def pair_gaps(edges: pd.DataFrame, max_pairs: int = 5000, seed: int = 0) -> np.ndarray:
    """Seconds between consecutive messages within undirected pairs (zero gaps dropped)."""
    s, r = edges["sender"].to_numpy(), edges["recipient"].to_numpy()
    df = pd.DataFrame({"a": np.minimum(s, r), "b": np.maximum(s, r), "ts": edges["ts"].to_numpy()})
    df = df.drop_duplicates()
    sizes = df.groupby(["a", "b"]).size()
    keep = sizes[sizes >= 2].index
    if len(keep) > max_pairs:
        rng = np.random.default_rng(seed)
        keep = keep[np.sort(rng.choice(len(keep), max_pairs, replace=False))]
    df = df.set_index(["a", "b"]).loc[keep].reset_index().sort_values(["a", "b", "ts"])
    gaps = df.groupby(["a", "b"])["ts"].diff().dropna().to_numpy()
    return gaps[gaps > 0]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fetch and parse reference corpora.")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--parse", action="store_true")
    args = p.parse_args(argv)
    if args.fetch:
        fetch()
    if args.parse:
        parse_enron()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
