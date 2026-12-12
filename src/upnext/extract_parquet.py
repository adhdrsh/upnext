"""Slim down ListenBrainz "spark" dumps (tar archives of Parquet files).

This is the preferred input. Unlike the JSON listens dump, the Parquet dump
carries `recording_mbid`, the song id ListenBrainz matched on its servers.
In the JSON dump only about 1% of listens have a usable id.

Each `listenbrainz-spark-dump-<id>.tar` holds one or more `N.parquet` files
with columns: listened_at, created, user_id, recording_msid, artist_name,
release_name, recording_name, recording_mbid, ...

Output: one slim Parquet file per archive with columns
    user, ts (unix seconds), recording_mbid, recording_msid, track, artist

Usage:
    python -m upnext.extract_parquet data/raw/incremental data/processed/listens \
        --since 2026-06-01
"""
from __future__ import annotations

import argparse
import json
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import duckdb


def extract_archive(tar_path: Path, out_path: Path, since: Optional[int] = None, until: Optional[int] = None) -> dict:
    """Convert one archive. Returns row counts for the report."""
    con = duckdb.connect()
    where = []
    if since is not None:
        where.append(f"epoch(listened_at) >= {int(since)}")
    if until is not None:
        where.append(f"epoch(listened_at) < {int(until)}")
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        parts = []
        with tarfile.open(tar_path, "r:") as tar:
            for member in tar:
                if member.isfile() and member.name.endswith(".parquet"):
                    # Flatten the name: never trust paths stored inside an archive.
                    target = Path(tmp) / f"{len(parts)}.parquet"
                    src = tar.extractfile(member)
                    with open(target, "wb") as dst:
                        while True:
                            chunk = src.read(1 << 24)
                            if not chunk:
                                break
                            dst.write(chunk)
                    parts.append(str(target))
        if not parts:
            return {"archive": tar_path.name, "rows_in": 0, "kept": 0, "kept_without_mbid": 0}
        rows_in = con.execute("SELECT count(*) FROM read_parquet(?)", [parts]).fetchone()[0]
        # Write under a temporary name, so a killed run never leaves a file that looks finished.
        tmp_out = out_path.with_suffix(".tmp")
        con.execute(
            f"""
            COPY (
                SELECT CAST(user_id AS VARCHAR) AS "user",
                       CAST(epoch(listened_at) AS BIGINT) AS ts,
                       recording_mbid, recording_msid,
                       recording_name AS track, artist_name AS artist
                FROM read_parquet(?) {where_sql}
            ) TO '{tmp_out}' (FORMAT parquet, COMPRESSION zstd)
            """,
            [parts],
        )
        tmp_out.replace(out_path)
    kept, no_mbid = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE recording_mbid IS NULL) FROM read_parquet(?)", [str(out_path)]
    ).fetchone()
    return {"archive": tar_path.name, "rows_in": rows_in, "kept": kept, "kept_without_mbid": no_mbid}


def extract_all(src_dir: Path, out_dir: Path, since: Optional[int] = None, until: Optional[int] = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / "extract_stats.json"
    # Keep the counts of archives extracted by earlier runs, so the totals cover every output file.
    earlier = json.loads(stats_path.read_text())["archives"] if stats_path.exists() else []
    done = {a["archive"]: a for a in earlier}
    for tar_path in sorted(src_dir.glob("*.tar")):
        out_path = out_dir / (tar_path.stem + ".parquet")
        if out_path.exists():
            print(f"skip {tar_path.name} (already extracted)")
            continue
        stats = extract_archive(tar_path, out_path, since, until)
        done[tar_path.name] = stats
        print(f"{tar_path.name}: kept {stats['kept']:,} of {stats['rows_in']:,}", flush=True)
    per_archive = [done[name] for name in sorted(done)]
    total = {k: sum(a[k] for a in per_archive) for k in ("rows_in", "kept", "kept_without_mbid")}
    total["archives"] = per_archive
    stats_path.write_text(json.dumps(total, indent=2))
    return total


def _date(s: str) -> int:
    return int(datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_dir", type=Path, help="folder of listenbrainz-spark-dump-*.tar files")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--since", type=_date, help="keep plays on or after YYYY-MM-DD (UTC)")
    ap.add_argument("--until", type=_date, help="keep plays before YYYY-MM-DD (UTC)")
    args = ap.parse_args()
    total = extract_all(args.src_dir, args.out_dir, args.since, args.until)
    print(json.dumps({k: v for k, v in total.items() if k != "archives"}, indent=2))


if __name__ == "__main__":
    main()
