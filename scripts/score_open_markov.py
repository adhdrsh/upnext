"""All-songs plan step 7: Markov and popularity over every song, scored on the open task.

The same 20,000 open test sittings and questions as reports/open_start.json. Both read the open ids
directly, so nothing is dropped from a history and any answer can be hit. Also the share of Markov's
hits that fall outside the 100,000 and outside the transformer's 425,461. Writes reports/open_markov.json.

    .venv/bin/python scripts/score_open_markov.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from upnext.evaluate import sample_sessions
from upnext.markov_table import MarkovTable
from upnext.open_task import KNOWN, TRANSFORMER, score_lookup, summarise
from upnext.sessions import load_sessions

ROOT = Path(__file__).resolve().parents[1]


class Popular:
    def __init__(self, top):
        self.top = top

    def recommend(self, prefix, k):
        return self.top[:k]


def main() -> None:
    t = time.time()
    test = sample_sessions(load_sessions(ROOT / "data/processed/sessions_open/test.parquet"), 20_000)
    table = MarkovTable(ROOT / "data/processed/markov_open")
    systems = {"markov_all": table, "popularity_all": Popular(table.top_)}
    rows = [score_lookup(s, systems) for s in test]
    out = summarise(rows, tuple(systems))
    flat = [r for rs in rows for r in rs]
    hits = np.array([r["answer"] for r in flat if r["markov_all_rr"] > 0])
    out["markov_all_hits"] = {"total": int(len(hits)), "outside_100k": float(np.mean(hits >= KNOWN)),
                              "outside_425k": float(np.mean(hits >= TRANSFORMER))}
    start = json.loads((ROOT / "reports/open_start.json").read_text())
    out["_check_same_questions"] = out["questions"] == start["starting_point"]["questions"]
    # Unpaired: reports/open_start.json keeps summaries, not per-sitting scores. Same sittings and questions.
    out["markov_all_minus_today"] = {}
    for sy in ("markov", "blend"):
        out["markov_all_minus_today"][sy] = round(out["markov_all"]["hit@20"]["mean"]
                                                  - start["starting_point"][sy]["hit@20"]["mean"], 4)
    out["seconds"] = round(time.time() - t)
    (ROOT / "reports/open_markov.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("by_answer",)}, indent=2))
    print(json.dumps(out["by_answer"], indent=2))


if __name__ == "__main__":
    main()
