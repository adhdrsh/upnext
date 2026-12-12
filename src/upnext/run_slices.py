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
from .sasrec import load_model
from .slices import SLICES, fresh_rows, load_sessions_with_meta, question_outcomes, sample_rows, slice_table, tag_questions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--max-test-sessions", type=int, default=20_000)
    ap.add_argument("--fresh", action="store_true",
                    help="score the test sittings outside that sample instead (docs/fresh_test_plan.md)")
    ap.add_argument("--weight", type=float, help="blend weight; default: the one saved in --blend-report")
    ap.add_argument("--blend-report", type=Path, default=Path("reports/blend.json"))
    ap.add_argument("--cache", type=Path, default=Path("data/processed/questions.parquet"))
    ap.add_argument("--out", type=Path, default=Path("reports/slices.json"))
    args = ap.parse_args()

    weight = args.weight if args.weight is not None else json.loads(args.blend_report.read_text())["_setup"]["weight"]
    train = pd.read_parquet(args.sessions_dir / "train.parquet").sort_values(["session_id", "pos"])
    meta = load_sessions_with_meta(args.sessions_dir / "test.parquet")
    sittings = fresh_rows(meta, args.max_test_sessions) if args.fresh else sample_rows(meta, args.max_test_sessions)
    num_items = len(pd.read_parquet(args.sessions_dir / "vocab.parquet", columns=["idx"]))
    print(f"test sittings scored: {len(sittings):,}   blend weight: {weight}", flush=True)

    seq = load_model(args.model).KIND               # "gru" or "sasrec": the sequence model's column name
    models = (seq, "markov", "blend")
    # The cache stores outcomes, so it is only valid for the model, weight and sittings it was built from.
    built_from = {"model": args.model.name, "weight": weight, "fresh": args.fresh, "max_test_sessions": args.max_test_sessions}
    stamp = args.cache.with_suffix(".json")
    if args.cache.exists():
        if stamp.exists():
            cached = json.loads(stamp.read_text())
            assert cached == built_from, f"{args.cache} was built from {cached}, not {built_from}; pass a different --cache"
        else:  # caches made before the stamp existed: record what they are being used as
            stamp.write_text(json.dumps(built_from))
        q = pd.read_parquet(args.cache)
        assert seq in q.columns, f"{args.cache} was built for another model; pass a different --cache"
        expected = int(sum(len(x) - 1 for x in sittings["items"]))
        assert len(q) == expected, f"{args.cache} holds {len(q):,} questions, these sittings have {expected:,}; pass a different --cache"
        print(f"read {len(q):,} cached questions from {args.cache}", flush=True)
    else:
        bounds = np.flatnonzero(np.diff(train["session_id"].to_numpy())) + 1
        train_sessions = [s for s in np.split(train["item_idx"].to_numpy(dtype=np.int64), bounds) if len(s) >= 2]
        gru = load_model(args.model)
        blend = Blend(gru, MarkovProbs().fit(train_sessions), weight)
        markov = MarkovNext().fit(train_sessions)
        q = question_outcomes(blend, markov, sittings["items"].to_list(), weight, args.k, progress_every=2000, seq=seq)
        q.to_parquet(args.cache)
        stamp.write_text(json.dumps(built_from))
        print(f"saved {len(q):,} questions to {args.cache}", flush=True)

    q = tag_questions(q, sittings, train, num_items)
    overall = q.groupby("sitting")[list(models)].mean().mean()
    results = {"_setup": {"model": args.model.name, "kind": seq, "k": args.k, "weight": weight, "fresh": args.fresh,
                          "sittings": int(len(sittings)),
                          "questions": int(len(q)), "taste_cuts_share_of_plays_in_top_10000": q.attrs["taste_cuts"],
                          "overall": {n: float(overall[n]) for n in models}}}
    print("overall  " + "  ".join(f"{n} {overall[n]:.4f}" for n in models))
    for column in SLICES:
        results[column] = slice_table(q, column, seq)
        print(f"\n{column}")
        print(f"  {'':<44}{'questions':>10}  {seq:>6} {'Markov':>6} {'blend':>6}   blend - Markov")
        for r in results[column]:
            d = r["blend_minus_markov"]
            print(f"  {str(r['label']):<44}{r['questions']:>10,}  {r[seq]['mean']:>6.3f} {r['markov']['mean']:>6.3f} "
                  f"{r['blend']['mean']:>6.3f}   {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
