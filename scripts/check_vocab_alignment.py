"""All-songs plan step 5: do the three vocabularies share one id space?

The hybrid blends Markov over every song with the transformer over songs with 5 or more plays, by song
index. That only works if a song has the same index everywhere: the transformer's vocabulary must be
exactly the first ids of the open vocabulary, and today's 100,000 the first 100,000, in the same order.
Nothing would fail loudly if they were not; the blend would quietly mix up songs. So this compares them
song by song, along with play counts and the sittings built from each.

Writes reports/open_vocab_check.json and exits non-zero if any check fails.

    .venv/bin/python scripts/check_vocab_alignment.py
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
DIRS = {"open": P / "sessions_open", "transformer": P / "sessions_5", "today": P / "sessions"}


def main() -> None:
    con = duckdb.connect()
    for name, d in DIRS.items():
        con.execute(f"CREATE TABLE v_{name} AS SELECT * FROM read_parquet(?)", [str(d / "vocab.parquet")])
    sizes = {n: con.execute(f"SELECT count(*) FROM v_{n}").fetchone()[0] for n in DIRS}
    checks = {}
    for small in ("transformer", "today"):
        # every id of the smaller vocabulary names the same song, with the same plays, as in the open one
        mismatched = con.execute(
            f"SELECT count(*) FROM v_{small} s LEFT JOIN v_open o USING (idx) "
            "WHERE o.item IS DISTINCT FROM s.item OR o.plays IS DISTINCT FROM s.plays").fetchone()[0]
        contiguous = con.execute(f"SELECT min(idx) = 0 AND max(idx) = count(*) - 1 FROM v_{small}").fetchone()[0]
        checks[f"{small}_ids_are_the_first_open_ids"] = bool(mismatched == 0 and contiguous)
        checks[f"{small}_mismatched_ids"] = mismatched
    # the transformer's vocabulary is exactly the open songs with 5 or more plays
    checks["transformer_vocab_is_open_songs_with_5_plus"] = con.execute(
        "SELECT (SELECT count(*) FROM v_open WHERE plays >= 5) = (SELECT count(*) FROM v_transformer) "
        "AND (SELECT min(plays) FROM v_transformer) >= 5 "
        "AND (SELECT max(plays) FROM v_open WHERE idx >= (SELECT count(*) FROM v_transformer)) < 5").fetchone()[0]
    bands = dict(zip(("5_or_more", "2_to_4", "1"), con.execute(
        "SELECT count(*) FILTER (plays >= 5), count(*) FILTER (plays BETWEEN 2 AND 4), count(*) FILTER (plays = 1) "
        "FROM v_open").fetchone()))

    # The sittings: the same split time and gap everywhere, and how much of each the vocabularies keep.
    stats = {n: json.loads((d / "session_stats.json").read_text()) for n, d in DIRS.items()}
    checks["same_split_and_gap"] = len({(s["split_ts"], s["gap_minutes"]) for s in stats.values()}) == 1
    sittings = {n: {split: stats[n][split] for split in ("train", "test")} for n in DIRS}
    # Every song in the transformer and today's sittings is in range of its vocabulary.
    for n in ("open", "transformer", "today"):
        bad = con.execute(
            f"SELECT count(*) FROM read_parquet(?) WHERE item_idx < 0 OR item_idx >= {sizes[n]}",
            [[str(DIRS[n] / "train.parquet"), str(DIRS[n] / "test.parquet")]]).fetchone()[0]
        checks[f"{n}_sittings_ids_in_range"] = bad == 0

    passed = all(v for k, v in checks.items() if not k.endswith("_mismatched_ids"))
    report = {"vocab_sizes": sizes, "open_songs_by_training_plays": bands, "sittings": sittings,
              "checks": checks, "passed": passed}
    out = ROOT / "reports/open_vocab_check.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if passed else "the vocabularies do not share one id space")


if __name__ == "__main__":
    main()
