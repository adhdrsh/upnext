"""Sittings that keep unknown songs in place, as context (all-songs plan, step 3).

sessions.py cuts sittings from every play with a recording id, then removes the songs outside the
vocabulary. This module repeats the same cut, with the same SQL steps, but keeps those songs, so a
model can be shown what was really played before each answer. The answers are unchanged: only known
songs are ever predicted, and they are the same questions as in train.parquet and test.parquet.

For each sitting it writes every play in order: the known songs (with their song index and their
position among known songs, `pos`, exactly as in train/test.parquet) and the unknown plays between
and before them (with their recording id and text, so they can be resolved). Unknown plays after the
last scored known song are left out: nothing is asked after them.

`check` confirms that the known songs of every sitting are exactly train.parquet and test.parquet.

Usage:
    python -m upnext.context data/processed/listens data/processed/sessions \
        --since 2026-11-22 --until 2026-12-07 --out data/processed/context
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional


def build(listens_dir: Path, sessions_dir: Path, out_dir: Path, since: Optional[int] = None,
          until: Optional[int] = None, gap_minutes: Optional[int] = None, min_len: int = 2, max_len: int = 50) -> dict:
    import duckdb

    stats = json.loads((sessions_dir / "session_stats.json").read_text())
    split_ts = stats["split_ts"]
    gap = (gap_minutes or stats["gap_minutes"]) * 60
    if stats.get("collapse_repeats"):
        raise ValueError("sittings built with --collapse-repeats are not supported here")
    window = "".join([f" AND ts >= {int(since)}" if since is not None else "",
                      f" AND ts < {int(until)}" if until is not None else ""])
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    # As sessions.py: one row per distinct (user, time, recording). The text is kept for resolving;
    # if a duplicate carried two spellings, the smaller one is kept.
    con.execute(
        f"""
        CREATE TABLE listens AS
        SELECT "user", ts, recording_mbid AS item, min(struct_pack(track := track, artist := artist)) AS name
        FROM read_parquet(?) WHERE recording_mbid IS NOT NULL{window}
        GROUP BY "user", ts, recording_mbid
        """,
        [str(listens_dir / "*.parquet")],
    )
    con.execute("CREATE TABLE vocab AS SELECT idx, item FROM read_parquet(?)", [str(sessions_dir / "vocab.parquet")])
    con.execute(
        f"""
        CREATE TABLE plays AS
        WITH gaps AS (
            SELECT "user", ts, item, name,
                   CASE WHEN ts - lag(ts) OVER w > {gap} THEN 1 ELSE 0 END AS new_session
            FROM listens WINDOW w AS (PARTITION BY "user" ORDER BY ts)
        ),
        numbered AS (
            SELECT "user", ts, item, name,
                   sum(new_session) OVER (PARTITION BY "user" ORDER BY ts ROWS UNBOUNDED PRECEDING) AS sess_no
            FROM gaps
        ),
        tagged AS (
            SELECT n.*, v.idx FROM numbered n LEFT JOIN vocab v USING (item)
        ),
        known_pos AS (  -- position among the known songs only, as sessions.py numbers them
            SELECT "user", sess_no, ts, item,
                   row_number() OVER (PARTITION BY "user", sess_no ORDER BY ts) - 1 AS pos,
                   count(*) OVER (PARTITION BY "user", sess_no) AS len,
                   min(ts) OVER (PARTITION BY "user", sess_no) AS start_ts
            FROM tagged WHERE idx IS NOT NULL
        ),
        kept AS (  -- the sittings sessions.py keeps, with the time of the last known song it keeps
            SELECT "user", sess_no, any_value(start_ts) AS start_ts, max(ts) FILTER (pos < {max_len}) AS last_ts
            FROM known_pos WHERE len >= {min_len} GROUP BY ALL
        )
        SELECT dense_rank() OVER (ORDER BY k."user", k.sess_no) - 1 AS session_id,
               k.start_ts, t.ts, t.item, t.idx, p.pos, t.name.track AS track, t.name.artist AS artist,
               CASE WHEN k.start_ts < {int(split_ts)} THEN 'train' ELSE 'test' END AS split
        FROM tagged t JOIN kept k USING ("user", sess_no)
        LEFT JOIN known_pos p ON p."user" = t."user" AND p.sess_no = t.sess_no AND p.ts = t.ts AND p.item = t.item
        WHERE t.ts <= k.last_ts AND (t.idx IS NULL OR p.pos < {max_len} OR t.ts = k.last_ts)  -- ties at the cut, settled below
        """
    )
    # Plays with the same timestamp have no defined order in sessions.py, so take the order of tied
    # known songs from train/test.parquet: within each (sitting, time), match songs one to one. A tie at
    # the 50-song cut also decides which song is kept; the known songs past the cut are dropped.
    con.execute("CREATE TABLE ref AS SELECT session_id, pos, item_idx AS idx FROM read_parquet(?)",
                [[str(sessions_dir / "train.parquet"), str(sessions_dir / "test.parquet")]])
    con.execute(
        """
        CREATE TABLE fix AS
        WITH c AS (SELECT session_id, ts, pos, idx,
                          row_number() OVER (PARTITION BY session_id, ts, idx ORDER BY pos) AS n
                   FROM plays WHERE idx IS NOT NULL),
             r AS (SELECT r.session_id, c.ts, r.pos, r.idx,
                          row_number() OVER (PARTITION BY r.session_id, c.ts, r.idx ORDER BY r.pos) AS n
                   FROM ref r JOIN c USING (session_id, pos))
        SELECT c.session_id, c.pos AS old_pos, r.pos AS new_pos FROM c JOIN r USING (session_id, ts, idx, n)
        """
    )
    matched, wanted = con.execute("SELECT (SELECT count(*) FROM fix), (SELECT count(*) FROM ref)").fetchone()
    if matched != wanted:
        raise ValueError(f"only {matched:,} of {wanted:,} known plays in train/test.parquet are matched")
    reordered = con.execute("SELECT count(*) FROM fix WHERE old_pos <> new_pos").fetchone()[0]
    cut = con.execute("DELETE FROM plays WHERE idx IS NOT NULL AND NOT EXISTS (SELECT 1 FROM fix f "
                      "WHERE f.session_id = plays.session_id AND f.old_pos = plays.pos)").fetchone()[0]
    con.execute("UPDATE plays SET pos = fix.new_pos FROM fix "
                "WHERE plays.session_id = fix.session_id AND plays.pos = fix.old_pos AND plays.idx IS NOT NULL")
    for split in ("train", "test"):
        con.execute(
            f"COPY (SELECT session_id, ts, item, idx, pos, track, artist FROM plays WHERE split = '{split}' "
            f"ORDER BY session_id, ts, pos NULLS FIRST) TO '{out_dir / (split + '.parquet')}' "
            "(FORMAT parquet, COMPRESSION zstd)"
        )
    out = {}
    for split in ("train", "test"):
        n_sess, known, unknown, sittings_with_unknown = con.execute(
            "SELECT count(DISTINCT session_id), count(idx), count(*) - count(idx), "
            "count(DISTINCT session_id) FILTER (idx IS NULL) FROM plays WHERE split = ?", [split]).fetchone()
        out[split] = {"sittings": n_sess, "known_plays": known, "unknown_plays": unknown,
                      "sittings_with_unknown": sittings_with_unknown}
    out["tied_known_plays_reordered"] = reordered
    out["tied_known_plays_past_the_cut_dropped"] = cut
    out.update(check(sessions_dir, out_dir))
    (out_dir / "context_stats.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def check(sessions_dir: Path, out_dir: Path) -> dict:
    """The known songs of every sitting, in order, must be exactly train.parquet / test.parquet."""
    import duckdb

    con = duckdb.connect()
    result = {}
    for split in ("train", "test"):
        a = str(sessions_dir / f"{split}.parquet")
        b = str(out_dir / f"{split}.parquet")
        missing, extra = con.execute(
            f"""
            SELECT (SELECT count(*) FROM (SELECT session_id, pos, item_idx FROM read_parquet('{a}')
                                          EXCEPT SELECT session_id, pos, idx FROM read_parquet('{b}') WHERE idx IS NOT NULL)),
                   (SELECT count(*) FROM (SELECT session_id, pos, idx FROM read_parquet('{b}') WHERE idx IS NOT NULL
                                          EXCEPT SELECT session_id, pos, item_idx FROM read_parquet('{a}')))
            """
        ).fetchone()
        result[f"{split}_known_songs_differ"] = missing + extra
    if any(result.values()):
        raise ValueError(f"the known songs do not match {sessions_dir}: {result}")
    return result


def load_context(path: Path):
    """Each sitting as a list of plays: (idx or -1, recording id, track, artist), in order, plus the
    known-only sitting (an int array, as load_sessions returns it). Sittings come in session order."""
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(path)
    out = []
    for _, g in df.groupby("session_id", sort=True):
        idx = g["idx"].fillna(-1).to_numpy(dtype=np.int64)
        out.append((idx, g["item"].tolist(), g["track"].tolist(), g["artist"].tolist()))
    return out


def main() -> None:
    from upnext.sessions import _date

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("listens_dir", type=Path)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("--since", type=_date)
    ap.add_argument("--until", type=_date)
    ap.add_argument("--out", type=Path, default=Path("data/processed/context"))
    args = ap.parse_args()
    print(json.dumps(build(args.listens_dir, args.sessions_dir, args.out, args.since, args.until), indent=2))


if __name__ == "__main__":
    main()
