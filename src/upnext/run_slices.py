"""Score GRU, Markov and the blend per question, then compare them inside slices.

The per-question results are cached, so changing or adding a slice does not
need the models to be scored again.

Usage:
    python -m upnext.run_slices data/processed/sessions data/processed/models/gru_large.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import MarkovNext
from .blend import Blend, MarkovProbs
from .gru import GRURecommender
from .slices import MODELS, SLICES, load_sessions_with_meta, question_outcomes, sample_rows, slice_table, tag_questions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--max-test-sessions", type=int, default=20_000)
    ap.add_argument("--weight", type=float, help="blend weight; default: the one saved in --blend-report")
    ap.add_argument("--blend-report", type=Path, default=Path("reports/blend.json"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed/questions.parquet"))
    ap.add_argument("--out", type=Path, default=Path("reports/slices.json"))
    args = ap.parse_args()

    weight = args.weight if args.weight is not None else json.loads(args.blend_report.read_text())["_setup"]["weight"]
    train = pd.read_parquet(args.sessions_dir / "train.parquet").sort_values(["session_id", "pos"])
    sittings = sample_rows(load_sessions_with_meta(args.sessions_dir / "test.parquet"), args.max_test_sessions)
    num_items = len(pd.read_parquet(args.sessions_dir / "vocab.parquet", columns=["idx"]))
    print(f"test sittings scored: {len(sittings):,}   blend weight: {weight}", flush=True)

    if args.cache.exists():
        q = pd.read_parquet(args.cache)
        print(f"read {len(q):,} cached questions from {args.cache}", flush=True)
    else:
        bounds = np.flatnonzero(np.diff(train["session_id"].to_numpy())) + 1
        train_sessions = [s for s in np.split(train["item_idx"].to_numpy(dtype=np.int64), bounds) if len(s) >= 2]
        gru = GRURecommender.load(args.model)
        blend = Blend(gru, MarkovProbs().fit(train_sessions), weight)
        markov = MarkovNext().fit(train_sessions)
        q = question_outcomes(blend, markov, sittings["items"].to_list(), weight, args.k, progress_every=2000)
        q.to_parquet(args.cache)
        print(f"saved {len(q):,} questions to {args.cache}", flush=True)

    q = tag_questions(q, sittings, train, num_items)
    overall = q.groupby("sitting")[list(MODELS)].mean().mean()
    results = {"_setup": {"model": args.model.name, "k": args.k, "weight": weight, "sittings": int(len(sittings)),
                          "questions": int(len(q)), "taste_cuts_share_of_plays_in_top_10000": q.attrs["taste_cuts"],
                          "overall": {n: float(overall[n]) for n in MODELS}}}
    print("overall  " + "  ".join(f"{n} {overall[n]:.4f}" for n in MODELS))
    for column in SLICES:
        results[column] = slice_table(q, column)
        print(f"\n{column}")
        print(f"  {'':<44}{'questions':>10}  {'GRU':>6} {'Markov':>6} {'blend':>6}   blend - Markov")
        for r in results[column]:
            d = r["blend_minus_markov"]
            print(f"  {str(r['label']):<44}{r['questions']:>10,}  {r['gru']['mean']:>6.3f} {r['markov']['mean']:>6.3f} "
                  f"{r['blend']['mean']:>6.3f}   {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
