"""Is a 30-minute gap a sensible place to cut sittings? (README, decisions still open)

The gaps between one user's consecutive plays, over the study's window (22 November to 6 December 2026),
with the same plays the session builder uses: plays with a recording id, duplicates removed. Reports the
share of gaps in bands, how many cuts each threshold would make, and how many gaps fall between 15 and
60 minutes, where the choice of threshold matters. Writes reports/session_gaps.json.

    .venv/bin/python scripts/measure_session_gaps.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
SINCE = int(datetime(2026, 11, 22, tzinfo=timezone.utc).timestamp())
UNTIL = int(datetime(2026, 12, 7, tzinfo=timezone.utc).timestamp())
EDGES_MIN = [0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 60, 90, 120, 240, 480, 1440, 10**9]
THRESHOLDS_MIN = [10, 15, 20, 30, 45, 60, 90, 120]


def main() -> None:
    con = duckdb.connect()
    con.execute(
        f"""CREATE TABLE gaps AS
            SELECT (ts - lag(ts) OVER (PARTITION BY "user" ORDER BY ts)) / 60.0 AS m
            FROM (SELECT DISTINCT "user", ts, recording_mbid FROM read_parquet(?)
                  WHERE recording_mbid IS NOT NULL AND ts >= {SINCE} AND ts < {UNTIL})""",
        [str(ROOT / "data/processed/listens/*.parquet")])
    con.execute("DELETE FROM gaps WHERE m IS NULL")
    total = con.execute("SELECT count(*) FROM gaps").fetchone()[0]
    bands = []
    for lo, hi in zip(EDGES_MIN[:-1], EDGES_MIN[1:]):
        n = con.execute("SELECT count(*) FROM gaps WHERE m >= ? AND m < ?", [lo, hi]).fetchone()[0]
        bands.append({"from_min": lo, "to_min": hi if hi < 10**9 else None, "gaps": n, "share": n / total,
                      "per_minute_of_band": n / total / (hi - lo) if hi < 10**9 else None})
    cuts = {str(t): con.execute("SELECT count(*) FROM gaps WHERE m > ?", [t]).fetchone()[0] for t in THRESHOLDS_MIN}
    q = con.execute("SELECT quantile_cont(m, [0.25, 0.5, 0.75, 0.9]) FROM gaps").fetchone()[0]
    out = {"window": "2026-11-22 to 2026-12-06 (UTC)", "gaps": total, "zero_gaps": con.execute(
               "SELECT count(*) FROM gaps WHERE m = 0").fetchone()[0],
           "quartiles_and_p90_minutes": [round(x, 2) for x in q], "bands": bands, "cuts_by_threshold_minutes": cuts,
           "between_15_and_60_min_share": con.execute(
               "SELECT avg(CASE WHEN m > 15 AND m <= 60 THEN 1.0 ELSE 0 END) FROM gaps").fetchone()[0]}
    (ROOT / "reports/session_gaps.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"{total:,} gaps; quartiles and p90 (min): {out['quartiles_and_p90_minutes']}")
    for b in bands:
        dens = "" if b["per_minute_of_band"] is None else f"  {b['per_minute_of_band'] * 100:7.3f}% per minute"
        print(f"{b['from_min']:>5} to {str(b['to_min']):>5} min  {b['share'] * 100:6.2f}%{dens}")
    base = cuts["30"]
    for t, n in cuts.items():
        print(f"cut at {t:>3} min: {n:,} cuts ({(n - base) / base * 100:+.1f}% vs 30 min)")
    print(f"gaps between 15 and 60 min: {out['between_15_and_60_min_share'] * 100:.2f}%")


if __name__ == "__main__":
    main()
