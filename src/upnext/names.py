"""A name index for every song heard in training, so any song can be looked up (all-songs plan, step 1).

From the training window only, the same plays sessions.py counts (a play submitted twice counts once),
three tables in one folder:

  recordings.parquet  every recording id heard (about 2.1 million): its usual (track, artist) spelling,
                      chosen exactly as catalogue.py chooses it, its plays, its text key, and its song
                      index if it is one of the known songs in vocab.parquet (else null)
  keys.parquet        every text key heard, with or without a recording id: the known song it points
                      to (the one most played under that key), and how many plays and known songs share it
  artists.parquet     every artist key with at least one known song: those songs, most played first

A text key is the track and artist after `normalise`: accents and case removed, "feat." credits cut,
punctuation turned into spaces. Two spellings with the same key are treated as the same song.

Usage:
    python -m upnext.names data/processed/listens data/processed/sessions --since 2026-11-22 \
        --out data/processed/names
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Optional

SEP = "\x1f"  # between the track and artist parts of a key; never in normalised text
_FEAT_TRACK = re.compile(r"\s*[\(\[]\s*(feat|ft|featuring|with)\b.*?[\)\]]|\s+(feat|ft|featuring)\b.*$")
_FEAT_ARTIST = re.compile(r"\s+(feat|ft|featuring)\b.*$")
_NOT_WORD = re.compile(r"[\W_]+")


def _plain(text: str) -> str:
    # NFKD splits accented letters into letter + mark; drop the marks; NFKC puts the rest back
    # together, so Hangul and other scripts come out as they went in.
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFKC", text).casefold()


def normalise(text: Optional[str], artist: bool = False) -> str:
    """Lower case, no accents, no "feat." credit, punctuation as single spaces."""
    if not isinstance(text, str):
        return ""
    t = _plain(text)
    t = (_FEAT_ARTIST if artist else _FEAT_TRACK).sub("", t)
    t = t.replace(".", "")  # "ft." and "u.s.a" lose their dots before punctuation becomes spaces
    return _NOT_WORD.sub(" ", t).strip()


def key(track: Optional[str], artist: Optional[str]) -> str:
    return normalise(track) + SEP + normalise(artist, artist=True)


def build(listens_dir: Path, sessions_dir: Path, out_dir: Path, since: Optional[int] = None) -> dict:
    import duckdb
    import pandas as pd

    split_ts = json.loads((sessions_dir / "session_stats.json").read_text())["split_ts"]
    window = f"ts < {int(split_ts)}" + (f" AND ts >= {int(since)}" if since is not None else "")
    con = duckdb.connect()
    con.execute("CREATE TABLE vocab AS SELECT idx, item FROM read_parquet(?)", [str(sessions_dir / "vocab.parquet")])
    # One row per play. Plays with a recording id are deduplicated as sessions.py does (user, time, id);
    # plays without one by (user, time, msid). A duplicate with two spellings keeps the smaller one.
    con.execute(
        f"""
        CREATE TABLE plays AS
        SELECT item, s.track AS track, s.artist AS artist FROM (
            SELECT recording_mbid AS item, min(struct_pack(track := track, artist := artist)) AS s
            FROM read_parquet($src) WHERE recording_mbid IS NOT NULL AND {window}
            GROUP BY "user", ts, recording_mbid
            UNION ALL
            SELECT NULL AS item, min(struct_pack(track := track, artist := artist)) AS s
            FROM read_parquet($src) WHERE recording_mbid IS NULL AND {window}
            GROUP BY "user", ts, recording_msid
        )
        """,
        {"src": str(listens_dir / "*.parquet")},
    )
    spell = con.execute("SELECT item, track, artist, count(*) AS n FROM plays GROUP BY ALL").df()

    # Normalise each distinct string once, then map.
    tracks = pd.Series(spell["track"].unique())
    artists = pd.Series(spell["artist"].unique())
    t_norm = dict(zip(tracks, (normalise(t) for t in tracks)))
    a_norm = dict(zip(artists, (normalise(a, artist=True) for a in artists)))
    spell["artist_key"] = spell["artist"].map(a_norm)
    spell["key"] = spell["track"].map(t_norm) + SEP + spell["artist_key"]
    con.register("spell", spell)

    # Usual spelling per recording: as catalogue.py (named first, most plays, then alphabetical).
    con.execute(
        """
        CREATE TABLE recordings AS
        SELECT r.item, r.track, r.artist, r.key, r.artist_key, r.plays, v.idx
        FROM (
            SELECT item, track, artist, key, artist_key,
                   sum(n) OVER (PARTITION BY item) AS plays,
                   row_number() OVER (PARTITION BY item ORDER BY (track IS NULL OR track = ''), n DESC, track, artist) AS r
            FROM spell WHERE item IS NOT NULL
        ) r LEFT JOIN vocab v USING (item)
        WHERE r.r = 1
        """
    )
    # Each key points to the known song most played under it.
    con.execute(
        """
        CREATE TABLE keys AS
        WITH known AS (
            SELECT s.key, v.idx, sum(s.n) AS n FROM spell s JOIN vocab v USING (item) GROUP BY s.key, v.idx
        ),
        best AS (
            SELECT key, idx, n AS idx_plays, count(*) OVER (PARTITION BY key) AS known_songs,
                   sum(n) OVER (PARTITION BY key) AS known_plays,
                   row_number() OVER (PARTITION BY key ORDER BY n DESC, idx) AS r
            FROM known
        )
        SELECT t.key, b.idx, coalesce(b.idx_plays, 0) AS idx_plays, coalesce(b.known_songs, 0) AS known_songs,
               coalesce(b.known_plays, 0) AS known_plays, t.plays
        FROM (SELECT key, sum(n) AS plays FROM spell GROUP BY key) t
        LEFT JOIN best b ON b.key = t.key AND b.r = 1
        """
    )
    con.execute(
        """
        CREATE TABLE artists AS
        SELECT artist_key, idx, plays, row_number() OVER (PARTITION BY artist_key ORDER BY plays DESC, idx) AS rank
        FROM recordings WHERE idx IS NOT NULL AND artist_key <> ''
        """
    )

    # Checks. Known songs must get the same usual spelling as catalogue.py; then, how often does a
    # play's text key alone find the song its recording id says it is?
    catalogue = sessions_dir.parent / "catalogue.parquet"
    stats = {}
    if catalogue.exists():
        stats["catalogue_disagreements"] = con.execute(
            "SELECT count(*) FROM recordings r JOIN read_parquet(?) c USING (item) "
            "WHERE r.track IS DISTINCT FROM c.track OR r.artist IS DISTINCT FROM c.artist", [str(catalogue)]
        ).fetchone()[0]
    names = ["recordings", "known_recordings", "keys", "keys_with_known_song", "keys_shared_by_known_songs",
             "artists_with_known_songs"]
    stats.update(dict(zip(names, con.execute(
        """SELECT (SELECT count(*) FROM recordings), (SELECT count(idx) FROM recordings),
                  (SELECT count(*) FROM keys), (SELECT count(idx) FROM keys),
                  (SELECT count(*) FROM keys WHERE known_songs > 1),
                  (SELECT count(DISTINCT artist_key) FROM artists)""").fetchone())))
    found, total, other = con.execute(
        """SELECT sum(s.n) FILTER (k.idx = v.idx), sum(s.n), sum(s.n) FILTER (k.idx <> v.idx)
           FROM spell s JOIN vocab v USING (item) JOIN keys k USING (key)"""
    ).fetchone()
    stats["known_plays"] = int(total)
    stats["key_finds_the_right_song"] = round(found / total, 4)
    stats["key_finds_another_known_song"] = round((other or 0) / total, 4)
    plays_no_id, keyed = con.execute(
        "SELECT sum(s.n), sum(s.n) FILTER (k.idx IS NOT NULL) FROM spell s JOIN keys k USING (key) WHERE s.item IS NULL"
    ).fetchone()
    stats["plays_without_id"] = int(plays_no_id or 0)
    stats["plays_without_id_matched_to_known_song"] = round((keyed or 0) / plays_no_id, 4) if plays_no_id else None
    unknown_id, unknown_keyed, unknown_artist = con.execute(
        """SELECT count(*), count(k.idx), count(*) FILTER (k.idx IS NULL AND r.artist_key IN (SELECT artist_key FROM artists))
           FROM recordings r JOIN keys k USING (key) WHERE r.idx IS NULL"""
    ).fetchone()
    stats["unknown_recordings"] = unknown_id
    stats["unknown_recordings_matched_by_key"] = unknown_keyed
    stats["unknown_recordings_left_with_known_artist"] = unknown_artist

    out_dir.mkdir(parents=True, exist_ok=True)
    for table, order in (("recordings", "plays DESC, item"), ("keys", "key"), ("artists", "artist_key, rank")):
        con.execute(f"COPY (SELECT * FROM {table} ORDER BY {order}) TO '{out_dir / (table + '.parquet')}' "
                    "(FORMAT parquet, COMPRESSION zstd)")
    (out_dir / "names_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main() -> None:
    from upnext.sessions import _date

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("listens_dir", type=Path)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("--since", type=_date, help="the --since the sessions were built with (YYYY-MM-DD, UTC)")
    ap.add_argument("--out", type=Path, default=Path("data/processed/names"))
    args = ap.parse_args()
    stats = build(args.listens_dir, args.sessions_dir, args.out, args.since)
    print(json.dumps(stats, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
