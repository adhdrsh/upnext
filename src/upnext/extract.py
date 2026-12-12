"""Turn a ListenBrainz listens dump into a slim Parquet table.

NOTE: prefer `upnext.extract_parquet`. Only about 1% of listens in the JSON
dump carry a recording id; the Parquet dump has the server-matched id.

The full dump is `listenbrainz-listens-dump-<id>-<date>-full.tar.zst`. Inside,
`listens/<year>/<month>.listens` hold one JSON document per line, starting in
2002. A daily (incremental) dump has a single `listens/0.listens`.

Output columns: user, ts (unix seconds), recording_mbid, track, artist.

Usage:
    python -m upnext.extract SOURCE data/processed/listens \
        --since 2026-01-01 --until 2026-07-01 --max-files 20

SOURCE is the .tar.zst archive (streamed, never unpacked to disk) or a
directory that already contains .listens files.
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema(
    [
        ("user", pa.string()),
        ("ts", pa.int64()),
        ("recording_mbid", pa.string()),
        ("recording_msid", pa.string()),
        ("track", pa.string()),
        ("artist", pa.string()),
    ]
)
BATCH_ROWS = 500_000


def parse_listen(line: bytes) -> Optional[dict]:
    """Return one slim row, or None if the line is unusable.

    The recording id comes from the server's `mbid_mapping` when present,
    else from the id the client submitted. Listens with neither are kept
    with recording_mbid=None so the caller can measure how many are lost.
    """
    try:
        d = json.loads(line)
    except ValueError:
        return None
    # The API calls the play time `listened_at`; the dump files call it `timestamp`.
    ts = d.get("listened_at", d.get("timestamp"))
    user = d.get("user_name")
    if user is None and d.get("user_id") is not None:
        user = str(d["user_id"])
    if ts is None or user is None:
        return None
    meta = d.get("track_metadata") or {}
    mbid = (meta.get("mbid_mapping") or {}).get("recording_mbid") or (
        meta.get("additional_info") or {}
    ).get("recording_mbid")
    return {
        "user": user,
        "ts": int(ts),
        "recording_mbid": mbid or None,
        "recording_msid": d.get("recording_msid") or (meta.get("additional_info") or {}).get("recording_msid"),
        "track": meta.get("track_name"),
        "artist": meta.get("artist_name"),
    }


def _listens_file_key(name: str) -> Tuple[int, str]:
    stem = Path(name).stem
    return (int(stem) if stem.isdigit() else 1 << 60, name)


def iter_listens_files(source: Path) -> Iterator[Tuple[str, Iterable[bytes]]]:
    """Yield (file name, line iterator) for each .listens file in source."""
    if str(source) != "-" and source.is_dir():
        files = sorted(source.rglob("*.listens"), key=lambda p: _listens_file_key(p.name))
        for path in files:
            with open(path, "rb") as fh:
                yield path.name, fh
        return
    import contextlib
    import sys

    try:
        import zstandard
    except ImportError:
        raise SystemExit('reading .tar.zst archives needs zstandard: pip install -e ".[json]"') from None

    # "-" reads the archive from stdin, so `curl URL | python -m upnext.extract - OUT`
    # never stores the (very large) archive on disk.
    opener = contextlib.nullcontext(sys.stdin.buffer) if str(source) == "-" else open(source, "rb")
    with opener as raw:
        reader = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(raw)
        with tarfile.open(fileobj=reader, mode="r|") as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(".listens"):
                    fh = tar.extractfile(member)
                    if fh is not None:
                        yield member.name, io.BufferedReader(fh)


def extract(
    source: Path,
    out_dir: Path,
    since: Optional[int] = None,
    until: Optional[int] = None,
    max_files: Optional[int] = None,
) -> dict:
    """Write Parquet parts to out_dir and return counts for the report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"files": 0, "lines": 0, "bad": 0, "out_of_window": 0, "kept": 0, "kept_without_mbid": 0}
    rows: list = []
    part = 0

    def flush() -> None:
        nonlocal rows, part
        if rows:
            table = pa.Table.from_pylist(rows, schema=SCHEMA)
            pq.write_table(table, out_dir / f"part-{part:05d}.parquet", compression="zstd")
            part += 1
            rows = []

    for name, lines in iter_listens_files(source):
        if max_files is not None and stats["files"] >= max_files:
            break
        stats["files"] += 1
        for line in lines:
            stats["lines"] += 1
            row = parse_listen(line)
            if row is None:
                stats["bad"] += 1
                continue
            if (since is not None and row["ts"] < since) or (until is not None and row["ts"] >= until):
                stats["out_of_window"] += 1
                continue
            stats["kept"] += 1
            if row["recording_mbid"] is None:
                stats["kept_without_mbid"] += 1
            rows.append(row)
            if len(rows) >= BATCH_ROWS:
                flush()
        print(f"{name}: {stats['kept']:,} listens kept so far", flush=True)
    flush()
    (out_dir / "extract_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def _date(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--since", type=_date, help="keep listens on or after YYYY-MM-DD (UTC)")
    ap.add_argument("--until", type=_date, help="keep listens before YYYY-MM-DD (UTC)")
    ap.add_argument("--max-files", type=int, help="stop after the first N .listens files")
    args = ap.parse_args()
    stats = extract(args.source, args.out_dir, args.since, args.until, args.max_files)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
