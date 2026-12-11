"""Markov over every song, counted once and saved (all-songs plan, step 7).

baselines.MarkovNext counts song pairs in Python dictionaries at start-up. That is fine for 100,000
songs; over 2.1 million it would be slow and memory-hungry. Here DuckDB counts them once and saves:

  pairs.parquet       every (song, next song) seen in training: its count, and its rank among the
                      song's followers. Rank follows MarkovNext exactly: most often first, ties in the
                      order the pair first appeared (Counter.most_common keeps insertion order).
  songs.parquet       per song: plays in the sittings and how many times anything followed it (for
                      probabilities), and its popularity rank, ordered as baselines.Popularity orders them.

MarkovTable loads them into flat arrays and answers like MarkovNext: the last song's top followers,
padded with the most played songs.

Usage:
    python -m upnext.markov_table data/processed/sessions_open --out data/processed/markov_open
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np


def build(sessions_dir: Path, out_dir: Path, max_session_id: Optional[int] = None,
          exclude_session_ids=None) -> dict:
    """Count the pairs of train.parquet. max_session_id: only sittings with a smaller id (for checks).
    exclude_session_ids: sittings left out (validation sittings, when the table is used for tuning)."""
    import duckdb

    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    conditions = []
    if max_session_id is not None:
        conditions.append(f"session_id < {int(max_session_id)}")
    if exclude_session_ids is not None:
        import pandas as pd

        con.register("excluded", pd.DataFrame({"session_id": np.asarray(exclude_session_ids, dtype=np.int64)}))
        conditions.append("session_id NOT IN (SELECT session_id FROM excluded)")
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    # A play's place in the order MarkovNext visits sittings: by sitting, then position (pos < 50).
    con.execute(
        f"""CREATE TABLE plays AS SELECT session_id, pos, item_idx AS song,
                   session_id::BIGINT * 64 + pos AS seen
            FROM read_parquet(?) {where}""", [str(sessions_dir / "train.parquet")])
    con.execute(
        """
        CREATE TABLE pairs AS
        SELECT song, next, n, row_number() OVER (PARTITION BY song ORDER BY n DESC, first) AS rank
        FROM (
            SELECT a.song, b.song AS next, count(*) AS n, min(a.seen) AS first
            FROM plays a JOIN plays b ON b.session_id = a.session_id AND b.pos = a.pos + 1
            GROUP BY ALL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE songs AS
        SELECT p.song, p.plays, coalesce(f.followed, 0) AS followed,
               row_number() OVER (ORDER BY p.plays DESC, p.first) AS pop_rank
        FROM (SELECT song, count(*) AS plays, min(seen) AS first FROM plays GROUP BY song) p
        LEFT JOIN (SELECT song, sum(n) AS followed FROM pairs GROUP BY song) f USING (song)
        """
    )
    con.execute(f"COPY (SELECT song, next, n, rank FROM pairs ORDER BY song, rank) TO '{out_dir / 'pairs.parquet'}' "
                "(FORMAT parquet, COMPRESSION zstd)")
    con.execute(f"COPY (SELECT * FROM songs ORDER BY song) TO '{out_dir / 'songs.parquet'}' "
                "(FORMAT parquet, COMPRESSION zstd)")
    stats = dict(zip(("pairs", "songs_with_followers", "transitions", "songs_played"), con.execute(
        "SELECT (SELECT count(*) FROM pairs), (SELECT count(DISTINCT song) FROM pairs), (SELECT sum(n) FROM pairs), "
        "(SELECT count(*) FROM songs)").fetchone()))
    stats = {k: int(v) for k, v in stats.items()}
    (out_dir / "markov_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


class MarkovTable:
    """Answers as baselines.MarkovNext(keep) would, from the saved table."""

    def __init__(self, table_dir: Path, keep: int = 200, popular: int = 1000):
        import pandas as pd

        pairs = pd.read_parquet(table_dir / "pairs.parquet", columns=["song", "next", "n", "rank"])
        pairs = pairs[pairs["rank"] <= keep]  # MarkovNext keeps a song's `keep` top followers
        song = pairs["song"].to_numpy(np.int64)
        self.next_ = pairs["next"].to_numpy(np.int32)
        self.count_ = pairs["n"].to_numpy(np.int32)
        size = int(max(song.max(initial=-1), pairs["next"].max() if len(pairs) else -1)) + 1
        songs = pd.read_parquet(table_dir / "songs.parquet")
        size = max(size, int(songs["song"].max()) + 1)
        # start[s]:start[s+1] are song s's followers, best first (pairs.parquet is sorted by song, rank)
        self.start_ = np.zeros(size + 1, dtype=np.int64)
        np.add.at(self.start_, song + 1, 1)
        np.cumsum(self.start_, out=self.start_)
        self.followed_ = np.zeros(size, dtype=np.int64)
        self.followed_[songs["song"].to_numpy()] = songs["followed"].to_numpy()
        self.top_ = songs.sort_values("pop_rank")["song"].to_numpy(np.int64)[:popular]

    def followers(self, song: int):
        """(followers best first, their counts) of one song, up to `keep`."""
        if not 0 <= song < len(self.start_) - 1:
            return np.empty(0, np.int64), np.empty(0, np.int64)
        a, b = self.start_[song], self.start_[song + 1]
        return self.next_[a:b].astype(np.int64), self.count_[a:b].astype(np.int64)

    def recommend(self, prefix: np.ndarray, k: int) -> np.ndarray:
        from .baselines import _pad

        return _pad(self.followers(int(prefix[-1]))[0][:k], self.top_, k)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/processed/markov_open"))
    ap.add_argument("--max-session-id", type=int, help="count only sittings with a smaller id (for checks)")
    args = ap.parse_args()
    t = time.time()
    stats = build(args.sessions_dir, args.out, args.max_session_id)
    print(json.dumps(stats, indent=2), f"\nsaved {args.out} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
