"""Build listening sessions and a time-based train/test split.

Steps, all in DuckDB so they scale past memory:
  1. keep listens that have a recording id, inside the date window, minus duplicates
  2. keep the `vocab_size` most-played recordings that have >= `min_plays`
  3. cut each user's stream into sessions at gaps longer than `gap_minutes`
  4. optionally collapse immediate repeats of the same song
  5. keep sessions with `min_len`..`max_len` plays
  6. sessions that START before `split_ts` are train, the rest are test

Splitting by session start time (never at random) is what stops the model
seeing the future. The vocabulary is counted on the training period only, so a
test song outside it is dropped. A song can still be in the vocabulary yet
never appear in train.parquet (its plays may all be in sittings filtered out by
length); no model can predict it, which costs every model alike.

Usage:
    python -m upnext.sessions data/processed/listens data/processed/sessions \
        --test-days 14
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional



def build_sessions(
    listens_dir: Path,
    out_dir: Path,
    gap_minutes: int = 30,
    min_plays: int = 5,
    vocab_size: int = 100_000,
    min_len: int = 2,
    max_len: int = 50,
    collapse_repeats: bool = False,
    split_ts: Optional[int] = None,
    test_days: int = 14,
    since: Optional[int] = None,
    until: Optional[int] = None,
) -> dict:
    import duckdb  # imported here so load_sessions works on machines without duckdb

    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    src = str(listens_dir / "*.parquet")

    # DISTINCT drops plays submitted twice (about 1.6% of rows in the real dumps).
    window = ""
    if since is not None:
        window += f" AND ts >= {int(since)}"
    if until is not None:
        window += f" AND ts < {int(until)}"
    con.execute(
        'CREATE TABLE listens AS SELECT DISTINCT "user", ts, recording_mbid AS item '
        f"FROM read_parquet(?) WHERE recording_mbid IS NOT NULL{window}",
        [src],
    )
    if split_ts is None:
        max_ts = con.execute("SELECT max(ts) FROM listens").fetchone()[0]
        split_ts = int(max_ts) - test_days * 86_400

    # Vocabulary comes from the training period only: no peeking at test popularity.
    con.execute(
        """
        CREATE TABLE vocab AS
        SELECT item, plays, row_number() OVER (ORDER BY plays DESC, item) - 1 AS idx
        FROM (SELECT item, count(*) AS plays FROM listens WHERE ts < ? GROUP BY item HAVING count(*) >= ?)
        QUALIFY idx < ?
        """,
        [split_ts, min_plays, vocab_size],
    )

    repeat_filter = "WHERE prev_item IS NULL OR item <> prev_item OR new_session = 1" if collapse_repeats else ""
    con.execute(
        f"""
        CREATE TABLE sess AS
        WITH gaps AS (
            SELECT user, ts, item,
                   CASE WHEN ts - lag(ts) OVER w > ? THEN 1 ELSE 0 END AS new_session,
                   lag(item) OVER w AS prev_item
            FROM listens
            WINDOW w AS (PARTITION BY user ORDER BY ts)
        ),
        numbered AS (
            SELECT user, ts, item,
                   sum(new_session) OVER (PARTITION BY user ORDER BY ts ROWS UNBOUNDED PRECEDING) AS sess_no
            FROM gaps {repeat_filter}
        ),
        in_vocab AS (
            SELECT n.user, n.sess_no, n.ts, v.idx AS item_idx
            FROM numbered n JOIN vocab v USING (item)
        ),
        sized AS (
            SELECT *, count(*) OVER s AS len, min(ts) OVER s AS start_ts,
                   row_number() OVER (PARTITION BY user, sess_no ORDER BY ts) - 1 AS pos
            FROM in_vocab
            WINDOW s AS (PARTITION BY user, sess_no)
        )
        SELECT dense_rank() OVER (ORDER BY user, sess_no) - 1 AS session_id,
               user, start_ts, pos, ts, item_idx,
               CASE WHEN start_ts < ? THEN 'train' ELSE 'test' END AS split
        FROM sized
        WHERE len >= ? AND pos < ?
        """,
        [gap_minutes * 60, split_ts, min_len, max_len],
    )

    for split in ("train", "test"):
        con.execute(
            f"COPY (SELECT session_id, user, start_ts, pos, item_idx FROM sess WHERE split = '{split}' "
            f"ORDER BY session_id, pos) TO '{out_dir / (split + '.parquet')}' (FORMAT parquet, COMPRESSION zstd)"
        )
    con.execute(f"COPY (SELECT idx, item, plays FROM vocab ORDER BY idx) TO '{out_dir / 'vocab.parquet'}' (FORMAT parquet)")

    stats = {
        "split_ts": split_ts,
        "gap_minutes": gap_minutes,
        "collapse_repeats": collapse_repeats,
        "vocab": con.execute("SELECT count(*) FROM vocab").fetchone()[0],
    }
    for split in ("train", "test"):
        n_sess, n_plays, n_users = con.execute(
            "SELECT count(DISTINCT session_id), count(*), count(DISTINCT user) FROM sess WHERE split = ?", [split]
        ).fetchone()
        stats[split] = {"sessions": n_sess, "plays": n_plays, "users": n_users}
    (out_dir / "session_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_sessions(path: Path) -> list:
    """Read a split back as a list of int arrays, one per session, in play order."""
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(path, columns=["session_id", "pos", "item_idx"]).sort_values(["session_id", "pos"])
    items = df["item_idx"].to_numpy(dtype=np.int64)
    bounds = np.flatnonzero(np.diff(df["session_id"].to_numpy())) + 1
    return [s for s in np.split(items, bounds) if len(s) >= 2]


def _date(s: str) -> int:
    from datetime import datetime, timezone

    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("listens_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--gap-minutes", type=int, default=30)
    ap.add_argument("--min-plays", type=int, default=5)
    ap.add_argument("--vocab-size", type=int, default=100_000)
    ap.add_argument("--min-len", type=int, default=2)
    ap.add_argument("--max-len", type=int, default=50)
    ap.add_argument("--collapse-repeats", action="store_true")
    ap.add_argument("--test-days", type=int, default=14)
    ap.add_argument("--since", type=_date, help="use plays on or after YYYY-MM-DD (UTC)")
    ap.add_argument("--until", type=_date, help="use plays before YYYY-MM-DD (UTC)")
    ap.add_argument("--split-date", type=_date, help="sessions starting on or after this date are test (overrides --test-days)")
    args = ap.parse_args()
    stats = build_sessions(
        args.listens_dir, args.out_dir, args.gap_minutes, args.min_plays, args.vocab_size,
        args.min_len, args.max_len, args.collapse_repeats, args.split_date, args.test_days,
        args.since, args.until,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
