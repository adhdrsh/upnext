"""Song names for the vocabulary, for the API and demo.

vocab.parquet holds only recording ids. This names each one by the
(track, artist) spelling most often submitted with it in the training period,
the same plays that ranked the vocabulary. One recording id can arrive with
several spellings, so the choice is a guess at the usual name, not a
canonical one.

The plays are counted exactly as sessions.py counts them (a play submitted
twice counts once), and build() checks that the counts match vocab.parquet,
which catches a wrong time window.

Usage:
    python -m upnext.catalogue data/processed/listens data/processed/sessions \
        --since 2026-11-22 --out data/processed/catalogue.parquet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional


def build(listens_dir: Path, sessions_dir: Path, out: Path, since: Optional[int] = None) -> dict:
    import duckdb

    split_ts = json.loads((sessions_dir / "session_stats.json").read_text())["split_ts"]
    window = f"ts < {int(split_ts)}" + (f" AND ts >= {int(since)}" if since is not None else "")
    con = duckdb.connect()
    con.execute("CREATE TABLE vocab AS SELECT * FROM read_parquet(?)", [str(sessions_dir / "vocab.parquet")])
    # One row per distinct (user, ts, recording), as in sessions.py. If a duplicate carried two spellings,
    # keep the smaller one so the result does not depend on file order.
    con.execute(
        f"""
        CREATE TABLE plays AS
        SELECT item, s.track AS track, s.artist AS artist
        FROM (
            SELECT recording_mbid AS item, min(struct_pack(track := track, artist := artist)) AS s
            FROM read_parquet(?)
            WHERE recording_mbid IS NOT NULL AND {window}
              AND recording_mbid IN (SELECT item FROM vocab)
            GROUP BY "user", ts, recording_mbid
        )
        """,
        [str(listens_dir / "*.parquet")],
    )
    # A named spelling beats a missing one; then the most plays; ties go to the alphabetically first.
    con.execute(
        """
        CREATE TABLE catalogue AS
        WITH spellings AS (
            SELECT item, track, artist, count(*) AS n FROM plays GROUP BY ALL
        ),
        ranked AS (
            SELECT *, row_number() OVER (
                       PARTITION BY item
                       ORDER BY (track IS NULL OR track = '') , n DESC, track, artist) AS r,
                   count(*) OVER (PARTITION BY item) AS spellings,
                   sum(n) OVER (PARTITION BY item) AS counted
            FROM spellings
        )
        SELECT v.idx, v.item, r.track, r.artist, v.plays, r.counted,
               r.n / r.counted AS name_share, r.spellings
        FROM vocab v LEFT JOIN ranked r ON r.item = v.item AND r.r = 1
        ORDER BY v.idx
        """
    )
    stats = dict(zip(
        ["recordings", "missing", "count_mismatch", "no_track", "no_artist", "one_spelling", "median_name_share"],
        con.execute(
            """
            SELECT count(*), count(*) FILTER (counted IS NULL),
                   count(*) FILTER (counted IS DISTINCT FROM plays),
                   count(*) FILTER (track IS NULL OR track = ''),
                   count(*) FILTER (artist IS NULL OR artist = ''),
                   count(*) FILTER (spellings = 1),
                   median(name_share)
            FROM catalogue
            """
        ).fetchone(),
    ))
    if stats["missing"] or stats["count_mismatch"]:
        raise ValueError(f"play counts do not match vocab.parquet; is the time window right? {stats}")
    out.parent.mkdir(parents=True, exist_ok=True)
    con.execute(
        f"COPY (SELECT idx, item, track, artist, plays, name_share, spellings FROM catalogue ORDER BY idx) "
        f"TO '{out}' (FORMAT parquet, COMPRESSION zstd)"
    )
    return stats


def main() -> None:
    from upnext.sessions import _date

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("listens_dir", type=Path)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("--since", type=_date, help="the --since the sessions were built with (YYYY-MM-DD, UTC)")
    ap.add_argument("--out", type=Path, default=Path("data/processed/catalogue.parquet"))
    args = ap.parse_args()
    stats = build(args.listens_dir, args.sessions_dir, args.out, args.since)
    print(json.dumps(stats, indent=2, default=float))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
