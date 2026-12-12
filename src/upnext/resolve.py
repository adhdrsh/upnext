"""Turn any song a person gives into something the models can use (all-songs plan, step 2).

A song comes as a recording id, as track and artist text, or both. The rules, in order:

  known      the recording id is one of the known songs (vocab.parquet)
  same name  otherwise, its text key (from the id's usual spelling, or from the text given) is one
             that a known song is played under; the most played such song is used
  artist     otherwise, the artist has known songs: an artist stand-in. Which of the artist's songs
             stands in is a rule step 3 chooses by measurement; the default is the most played
  unknown    otherwise

Every result says which rule applied, so nothing is hidden from the caller.

The index (names.py) is queried through DuckDB, not loaded into Python dictionaries: 2.1 million
recording ids as Python strings would cost far more memory than the tables themselves.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from .names import SEP, key, normalise

RULES = ("known", "same name", "artist", "unknown")
Song = Union[str, Dict[str, Optional[str]]]


class Resolver:
    def __init__(self, names_dir: Path):
        import duckdb

        names_dir = Path(names_dir)
        self._main = con = duckdb.connect()
        self._local = threading.local()
        con.execute(
            "CREATE TABLE recordings AS SELECT item, key, artist_key, idx, track, artist, plays FROM read_parquet(?)",
            [str(names_dir / "recordings.parquet")])
        con.execute("CREATE TABLE keys AS SELECT key, idx FROM read_parquet(?) WHERE idx IS NOT NULL",
                    [str(names_dir / "keys.parquet")])
        con.execute("CREATE TABLE artists AS SELECT artist_key, idx, rank FROM read_parquet(?)",
                    [str(names_dir / "artists.parquet")])
        for table, column in (("recordings", "item"), ("keys", "key"), ("artists", "artist_key")):
            con.execute(f"CREATE INDEX {table}_{column.replace('_', '')} ON {table} ({column})")

    @property
    def con(self):
        """A DuckDB cursor for the calling thread: one connection must not be used by two threads at once,
        and the API answers requests on several threads."""
        cur = getattr(self._local, "cur", None)
        if cur is None:
            cur = self._local.cur = self._main.cursor()
        return cur

    def resolve(self, songs: Sequence[Song]) -> List[Dict]:
        """One result per song, in order: {"rule", "idx", "recording_id", "track", "artist", "artist_key"}.

        A song is a recording id string, or a dict with "recording_id" and/or "track" and "artist".
        "idx" is the known song to use (None when unknown); for "artist" it is the artist's most
        played known song.
        """
        asked = []
        for s in songs:
            s = {"recording_id": s} if isinstance(s, str) else dict(s)
            text_key = key(s.get("track"), s.get("artist")) if s.get("track") or s.get("artist") else None
            asked.append((s.get("recording_id"), text_key))
        if not asked:
            return []
        rows = self.con.execute(
            f"""
            WITH asked AS (SELECT * FROM (VALUES {', '.join(['(?::INTEGER, ?::VARCHAR, ?::VARCHAR)'] * len(asked))}) t(n, item, text_key))
            SELECT a.n, r.idx AS known_idx, r.track, r.artist,
                   coalesce(r.key, a.text_key) AS k,
                   coalesce(r.artist_key, split_part(a.text_key, '{SEP}', 2)) AS ak,
                   kk.idx AS name_idx, ar.idx AS artist_idx
            FROM asked a
            LEFT JOIN recordings r ON r.item = a.item
            LEFT JOIN keys kk ON kk.key = coalesce(r.key, a.text_key)
            LEFT JOIN artists ar ON ar.artist_key = coalesce(r.artist_key, split_part(a.text_key, '{SEP}', 2))
                                 AND ar.rank = 1
            ORDER BY a.n
            """,
            [v for n, (item, k) in enumerate(asked) for v in (n, item, k)],
        ).fetchall()
        out = []
        for (n, known, track, artist, k, ak, by_name, by_artist), (item, _) in zip(rows, asked):
            if known is not None:
                rule, idx = "known", known
            elif by_name is not None:
                rule, idx = "same name", by_name
            elif by_artist is not None and ak:
                rule, idx = "artist", by_artist
            else:
                rule, idx = "unknown", None
            out.append({"rule": rule, "idx": None if idx is None else int(idx), "recording_id": item,
                        "track": track, "artist": artist, "artist_key": ak or None})
        return out

    def search(self, query: str, limit: int = 20) -> List[Dict]:
        """Recordings whose track or artist contains the query (case ignored), most played first,
        among every recording heard in training. "idx" is None for songs that cannot be recommended."""
        q = query.strip()
        if not q:
            return []
        like = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        rows = self.con.execute(
            "SELECT item, track, artist, plays, idx FROM recordings "
            "WHERE track ILIKE ? ESCAPE '\\' OR artist ILIKE ? ESCAPE '\\' ORDER BY plays DESC, idx NULLS LAST, item LIMIT ?",
            [like, like, int(limit)]).fetchall()
        return [{"recording_id": item, "track": track, "artist": artist, "plays": int(plays),
                 "idx": None if idx is None else int(idx)} for item, track, artist, plays, idx in rows]

    def size(self) -> int:
        return self.con.execute("SELECT count(*) FROM recordings").fetchone()[0]

    def artist_songs(self, artist_key: str, limit: int = 50) -> List[int]:
        """An artist's known songs, most played first: the pool a stand-in rule picks from."""
        return [r[0] for r in self.con.execute(
            "SELECT idx FROM artists WHERE artist_key = ? ORDER BY rank LIMIT ?", [artist_key, limit]).fetchall()]

    def rules_for_all_recordings(self):
        """The rule and song for every recording id in the index, in one table, for scoring whole sittings."""
        return self.con.execute(
            """
            SELECT r.item, CASE WHEN r.idx IS NOT NULL THEN 'known' WHEN kk.idx IS NOT NULL THEN 'same name'
                                WHEN ar.idx IS NOT NULL THEN 'artist' ELSE 'unknown' END AS rule,
                   coalesce(r.idx, kk.idx, ar.idx) AS idx, r.artist_key
            FROM recordings r
            LEFT JOIN keys kk ON kk.key = r.key
            LEFT JOIN artists ar ON ar.artist_key = r.artist_key AND ar.rank = 1 AND r.artist_key <> ''
            """
        ).df()


__all__ = ["Resolver", "OpenResolver", "RULES", "normalise"]


class OpenResolver(Resolver):
    """The resolver for the open service (all-songs plan step 10): every song heard in training can be
    recommended, so its id in the open vocabulary is the song used.

      known      the recording id was heard in training (any of the 2.1 million): used as itself
      same name  otherwise, the text given matches a song's name: the song a known spelling points to
                 (as Resolver), else the most played song heard in training under that name
      artist     otherwise, the artist was heard in training: skipped, as step 3 chose
      unknown    otherwise: skipped

    The open vocabulary is ordered as the 100,000 known songs are (plays, then id), so a known song's
    index is the same in both (checked in step 5). Names and play counts are read from DuckDB, so the
    2.1 million songs never become Python strings.
    """

    def __init__(self, names_dir: Path, open_vocab: Path):
        super().__init__(names_dir)
        con = self._main
        con.execute("CREATE TABLE vocab AS SELECT item, idx AS oidx FROM read_parquet(?)", [str(open_vocab)])
        con.execute("ALTER TABLE recordings ADD COLUMN oidx BIGINT")
        con.execute("UPDATE recordings SET oidx = v.oidx FROM vocab v WHERE v.item = recordings.item")
        missing = con.execute("SELECT count(*) FROM recordings WHERE oidx IS NULL").fetchone()[0]
        extra = con.execute("SELECT (SELECT count(*) FROM vocab) - (SELECT count(*) FROM recordings)").fetchone()[0]
        if missing or extra:
            raise ValueError(f"the name index and the open vocabulary differ ({missing} without an id, {extra} more ids)")
        con.execute("DROP TABLE vocab")
        con.execute("CREATE TABLE open_keys AS SELECT key, min(oidx) AS oidx FROM recordings WHERE key IS NOT NULL GROUP BY key")
        con.execute("CREATE INDEX open_keys_key ON open_keys (key)")
        con.execute("CREATE INDEX recordings_oidx ON recordings (oidx)")

    def resolve(self, songs: Sequence[Song]) -> List[Dict]:
        asked = []
        for s in songs:
            s = {"recording_id": s} if isinstance(s, str) else dict(s)
            text_key = key(s.get("track"), s.get("artist")) if s.get("track") or s.get("artist") else None
            asked.append((s.get("recording_id"), text_key))
        if not asked:
            return []
        rows = self.con.execute(
            f"""
            WITH asked AS (SELECT * FROM (VALUES {', '.join(['(?::INTEGER, ?::VARCHAR, ?::VARCHAR)'] * len(asked))}) t(n, item, text_key))
            SELECT a.n, r.oidx, r.track, r.artist, split_part(a.text_key, '{SEP}', 2) AS ak,
                   coalesce(kk.idx, ok.oidx) AS name_idx, ar.idx AS artist_idx
            FROM asked a
            LEFT JOIN recordings r ON r.item = a.item
            LEFT JOIN keys kk ON kk.key = a.text_key
            LEFT JOIN open_keys ok ON ok.key = a.text_key
            LEFT JOIN artists ar ON ar.artist_key = split_part(a.text_key, '{SEP}', 2) AND ar.rank = 1
            ORDER BY a.n
            """,
            [v for n, (item, k) in enumerate(asked) for v in (n, item, k)],
        ).fetchall()
        out = []
        for (n, heard, track, artist, ak, by_name, by_artist), (item, _) in zip(rows, asked):
            if heard is not None:
                rule, idx = "known", heard
            elif by_name is not None:
                rule, idx = "same name", by_name
            elif by_artist is not None and ak:
                rule, idx = "artist", None
            else:
                rule, idx = "unknown", None
            out.append({"rule": rule, "idx": None if idx is None else int(idx), "recording_id": item,
                        "track": track, "artist": artist, "artist_key": ak or None})
        return out

    def songs(self, oidx: Sequence[int]) -> List[Dict]:
        """recording id, track, artist and plays of songs by open index, in the order given."""
        ids = [int(i) for i in oidx]
        if not ids:
            return []
        rows = self.con.execute(
            f"""SELECT a.n, r.item, r.track, r.artist, r.plays
                FROM (VALUES {', '.join(['(?::INTEGER, ?::BIGINT)'] * len(ids))}) a(n, oidx)
                JOIN recordings r ON r.oidx = a.oidx ORDER BY a.n""",
            [v for n, i in enumerate(ids) for v in (n, i)]).fetchall()
        if len(rows) != len(ids):
            raise ValueError("an index outside the open vocabulary")
        return [{"recording_id": item, "track": track, "artist": artist, "plays": int(plays)}
                for _, item, track, artist, plays in rows]

    def search(self, query: str, limit: int = 20) -> List[Dict]:
        q = query.strip()
        if not q:
            return []
        like = "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        rows = self.con.execute(
            "SELECT item, track, artist, plays, oidx FROM recordings "
            "WHERE track ILIKE ? ESCAPE '\\' OR artist ILIKE ? ESCAPE '\\' ORDER BY plays DESC, oidx LIMIT ?",
            [like, like, int(limit)]).fetchall()
        return [{"recording_id": item, "track": track, "artist": artist, "plays": int(plays), "idx": int(oidx)}
                for item, track, artist, plays, oidx in rows]
