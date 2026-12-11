"""All-songs plan step 7: does the saved Markov table rank exactly as MarkovNext?

Fits baselines.MarkovNext (Python dictionaries) on the same open training sittings the table was counted
from, then compares their top 20 on 2,000 random prefixes of open test sittings and 2,000 of training
sittings. Also times both and records memory. Writes reports/markov_table_check.json.

    .venv/bin/python scripts/check_markov_table.py
"""
from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import numpy as np

from upnext.baselines import MarkovNext
from upnext.markov_table import MarkovTable
from upnext.sessions import load_sessions

ROOT = Path(__file__).resolve().parents[1]
OPEN = ROOT / "data/processed/sessions_open"
TABLE = ROOT / "data/processed/markov_open"
N, K = 2000, 20


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # bytes on macOS


def main() -> None:
    train = load_sessions(OPEN / "train.parquet")
    test = load_sessions(OPEN / "test.parquet")
    base = peak_mb()
    t = time.time()
    table = MarkovTable(TABLE)
    table_seconds, table_mb = time.time() - t, peak_mb() - base
    t = time.time()
    ref = MarkovNext().fit(train)
    dict_seconds = time.time() - t

    rng = np.random.default_rng(0)
    same, compared = {}, {}
    for name, sittings in (("test", test), ("train", train)):
        ok = 0
        for i in rng.choice(len(sittings), N, replace=False):
            s = sittings[i]
            prefix = s[: int(rng.integers(1, len(s)))]
            ok += table.recommend(prefix, K).tolist() == ref.recommend(prefix, K).tolist()
        same[name], compared[name] = ok, N
    popular_same = table.top_[:K].tolist() == ref.pop_.top_[:K].tolist()
    report = {"sittings": len(train), "prefixes_compared": compared, "identical_top20": same,
              "popularity_top20_identical": popular_same,
              "table_load_seconds": round(table_seconds, 1), "table_memory_mb_about": round(table_mb),
              "markovnext_fit_seconds": round(dict_seconds, 1),
              "peak_memory_mb_with_both": round(peak_mb()),
              "passed": popular_same and all(same[n] == compared[n] for n in same)}
    (ROOT / "reports/markov_table_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else "the table does not rank as MarkovNext")


if __name__ == "__main__":
    main()
