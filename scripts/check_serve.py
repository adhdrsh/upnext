"""Plan step 2 check: does the service rank exactly as the evaluation code did?

For 1,000 test prefixes (one random prefix from each of 1,000 random test sittings), compare the
service's top 20 with the evaluation code's, for all three systems:
  markov       MarkovNext().recommend(prefix), as in run_baselines and run_fresh
  transformer  the top of Blend.parts over the whole sitting, as run_fresh scored it
  blend        rank(Blend.parts(...)) over the whole sitting, as run_fresh scored it

The evaluation scored each sitting in one pass; the service sees one prefix at a time. A
transformer gives very slightly different numbers for the same prefix in the two cases (float
arithmetic over different lengths), which can swap songs whose scores are nearly tied. So a
mismatch is reported with the largest score gap between the swapped songs, and the check passes
only if every list is identical or differs only by swaps of near-ties (gap below 1e-5). Nothing is
chosen from these prefixes, so using test sittings does not touch any result.

    .venv/bin/python scripts/check_serve.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from upnext.baselines import MarkovNext
from upnext.blend import Blend, MarkovProbs, rank
from upnext.serve import Recommender
from upnext.sessions import load_sessions

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "data/processed/sessions"
K, N, TIE = 20, 1000, 1e-5


def main() -> None:
    torch.set_num_threads(2)
    t = time.time()
    rec = Recommender.from_files(SESSIONS, ROOT / "data/processed/models/sasrec_128.pt",
                                 ROOT / "reports/blend_sasrec.json", ROOT / "data/processed/catalogue.parquet",
                                 names_dir=ROOT / "data/processed/names")  # the service as it runs: with the name index
    load_seconds = time.time() - t
    print(f"loaded in {load_seconds:.1f} s (Markov fits {rec.fit_seconds:.1f} s), weight {rec.weight}", flush=True)

    # the evaluation code's own objects, built separately from the service's
    train = load_sessions(SESSIONS / "train.parquet")
    test = load_sessions(SESSIONS / "test.parquet")
    markov = MarkovNext().fit(train)
    blend = Blend(rec.model, MarkovProbs().fit(train), rec.weight)

    rng = np.random.default_rng(1)
    picks = rng.choice(len(test), N, replace=False)
    result = {s: {"identical": 0, "near_tie_swaps": 0, "different": 0, "largest_gap": 0.0} for s in
              ("markov", "transformer", "blend")}
    via_ids = 0
    for n, i in enumerate(picks):
        s = test[i]
        t = int(rng.integers(1, len(s)))
        prefix = s[:t]
        parts = list(blend.parts(s))[t - 1]
        expected = {"markov": markov.recommend(prefix, K), "transformer": parts[0][:K],
                    "blend": rank(parts, rec.weight, K)}
        # scores in the evaluation's pass, to size any swap
        score = {"transformer": dict(zip(parts[0].tolist(), parts[1].tolist())),
                 "blend": dict(zip(parts[0].tolist(), (rec.weight * parts[2] + (1 - rec.weight) * parts[1]).tolist()))}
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
        # the full API path: recording ids in, the same list out
        ids = rec.catalogue["item"].to_numpy()[prefix].tolist()
        out = rec.recommend(ids, K, "blend")
        via_ids += ([x["recording_id"] for x in out["results"]] == rec.catalogue["item"].to_numpy()[
            rec.ranked(prefix, K, "blend")].tolist() and all(r["rule"] == "known" for r in out["resolution"]))
        if (n + 1) % 200 == 0:
            print(f"  {n + 1} prefixes", flush=True)

    passed = all(r["different"] == 0 for r in result.values()) and via_ids == N
    report = {"prefixes": N, "k": K, "near_tie_below": TIE, "systems": result, "recording_id_path_identical": via_ids,
              "load_seconds": round(load_seconds, 1), "markov_fit_seconds": round(rec.fit_seconds, 1), "passed": passed}
    print(json.dumps(report, indent=2))
    (ROOT / "reports/serve_check.json").write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0 if passed else "the service does not rank as the evaluation code did")


if __name__ == "__main__":
    main()
