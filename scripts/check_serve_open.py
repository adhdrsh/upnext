"""All-songs plan step 10 check: does the open service rank exactly as the open-task evaluation did?

For 1,000 questions of the 20,000-sitting open test sample (one random question from each of 1,000
random sittings), compare the service's top 20 with the evaluation's, for all three systems:
  markov       MarkovTable.recommend(prefix), as scripts/score_open_markov.py scored it
  transformer  the transformer's top 20 in the saved parts (popularity with no usable history), as
               open_hybrid.transformer_alone scored it
  blend        open_hybrid.Candidates at the chosen weight, as scripts/score_open_hybrid.py scored it

The evaluation read each sitting in one causal pass; the service reads one history at a time, which
changes the transformer's numbers in the last digits and can swap songs whose scores are nearly tied.
A mismatch is reported with the largest score gap between the swapped songs; the check passes only if
every list is identical or differs only by swaps below 1e-5. The full API path (recording ids in, named
songs out) must give the same list. Nothing is chosen from these prefixes.

    .venv/bin/python scripts/check_serve_open.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from upnext.evaluate import sample_sessions
from upnext.markov_table import MarkovTable
from upnext.open_hybrid import Candidates
from upnext.serve_open import OpenRecommender
from upnext.sessions import load_sessions

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
K, N, TIE = 20, 1000, 1e-5


def main() -> None:
    torch.set_num_threads(2)
    t = time.time()
    rec = OpenRecommender.from_files(P / "models/sasrec_425k.pt", P / "markov_open", P / "hybrid", P / "names",
                                     P / "sessions_open", ROOT / "reports/open_hybrid_val.json")
    load_seconds = time.time() - t
    print(f"loaded in {load_seconds:.1f} s, weight {rec.weight}", flush=True)

    # the evaluation's own objects, built separately from the service's
    test = sample_sessions(load_sessions(P / "sessions_open/test.parquet"), 20_000)
    parts = dict(np.load(P / "hybrid/open/parts_test.npz"))
    cands = Candidates(parts, test, MarkovTable(P / "markov_open", keep=100))
    markov = MarkovTable(P / "markov_open")
    items = pd.read_parquet(P / "sessions_open/vocab.parquet").sort_values("idx")["item"].to_numpy()
    starts = np.concatenate([[0], np.cumsum([len(s) - 1 for s in test])])

    rng = np.random.default_rng(1)
    result = {s: {"identical": 0, "near_tie_swaps": 0, "different": 0, "largest_gap": 0.0}
              for s in ("markov", "transformer", "blend")}
    via_ids = no_history = 0
    for n, i in enumerate(rng.choice(len(test), N, replace=False)):
        s = test[i]
        t = int(rng.integers(1, len(s)))
        prefix, q = s[:t], starts[i] + t - 1
        has = parts["used"][q] > 0
        no_history += not has
        blend_top, blend_score = cands.top(q, rec.weight)
        t_ids = parts["top_ids"][q][:K].astype(np.int64)
        expected = {"markov": markov.recommend(prefix, K),
                    "transformer": t_ids if has else markov.top_[:K],
                    "blend": blend_top}
        score = {"transformer": dict(zip(parts["top_ids"][q].tolist(), parts["top_p"][q].tolist())),
                 "blend": blend_score}
        for system, want in expected.items():
            got = rec.ranked(prefix, K, system)
            r = result[system]
            if got.tolist() == want.tolist():
                r["identical"] += 1
                continue
            sc = score.get(system)
            moved = set(got.tolist()) ^ set(want.tolist()) | {a for a, b in zip(got.tolist(), want.tolist()) if a != b}
            gap = (max(sc.get(x, 0.0) for x in moved) - min(sc.get(x, 0.0) for x in moved)) if sc else float("inf")
            r["largest_gap"] = max(r["largest_gap"], gap)
            r["near_tie_swaps" if gap < TIE else "different"] += 1
        out = rec.recommend(items[prefix].tolist(), K, "blend")
        via_ids += ([x["recording_id"] for x in out["results"]] == items[rec.ranked(prefix, K, "blend")].tolist()
                    and all(r["rule"] == "known" for r in out["resolution"]))
        if (n + 1) % 200 == 0:
            print(f"  {n + 1} questions", flush=True)

    passed = all(r["different"] == 0 for r in result.values()) and via_ids == N
    report = {"questions": N, "k": K, "near_tie_below": TIE, "weight": rec.weight,
              "questions_with_no_usable_history": no_history, "systems": result,
              "recording_id_path_identical": via_ids, "load_seconds": round(load_seconds, 1), "passed": passed}
    print(json.dumps(report, indent=2))
    (ROOT / "reports/serve_open_check.json").write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0 if passed else "the open service does not rank as the evaluation did")


if __name__ == "__main__":
    main()
