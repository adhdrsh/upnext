"""Fit and score every baseline, and write the results table.

Usage:
    python -m upnext.run_baselines data/processed/sessions --k 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baselines import BASELINES
from .evaluate import bootstrap_ci, paired_diff_ci, session_scores
from .sessions import load_sessions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--max-test-sessions", type=int, default=20_000)
    ap.add_argument("--out", type=Path, default=Path("reports/baselines.json"))
    args = ap.parse_args()

    train = load_sessions(args.sessions_dir / "train.parquet")
    test = load_sessions(args.sessions_dir / "test.parquet")
    print(f"train sessions: {len(train):,}   test sessions: {len(test):,}")

    raw, results = {}, {}
    for name, cls in BASELINES.items():
        model = cls().fit(train)
        raw[name] = session_scores(model, test, args.k, args.max_test_sessions)
        results[name] = {m: bootstrap_ci(v) for m, v in raw[name].items()}
        row = "  ".join(f"{m} {r['mean']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]" for m, r in results[name].items())
        print(f"{name:<12} {row}")

    hit = f"hit@{args.k}"
    results["markov_minus_cooc"] = {hit: paired_diff_ci(raw["markov"][hit], raw["cooc"][hit])}
    d = results["markov_minus_cooc"][hit]
    print(f"markov - cooc on {hit}: {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
