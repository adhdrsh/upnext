"""Train the GRU on the real sittings and score it against the Markov baseline.

Both models are scored on the same random sample of test sittings, so the
difference between them gets a paired confidence interval.

Usage:
    python -m upnext.run_gru data/processed/sessions --k 20
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .baselines import MarkovNext
from .evaluate import bootstrap_ci, paired_diff_ci, session_scores
from .gru import GRURecommender
from .sessions import load_sessions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--max-test-sessions", type=int, default=20_000)
    ap.add_argument("--max-train-sessions", type=int, help="train on a random sample (for quick trials)")
    ap.add_argument("--emb-dim", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-epochs", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, help="limit CPU threads (2 keeps a fanless laptop from overheating)")
    ap.add_argument("--num-sampled", type=int, default=2000, help="random negatives per step; 0 = score every song")
    ap.add_argument("--out", type=Path, default=Path("reports/gru.json"))
    ap.add_argument("--save-model", type=Path, default=Path("data/processed/models/gru.pt"))
    args = ap.parse_args()

    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    args.save_model.parent.mkdir(parents=True, exist_ok=True)
    train = load_sessions(args.sessions_dir / "train.parquet")
    test = load_sessions(args.sessions_dir / "test.parquet")
    vocab = len(pd.read_parquet(args.sessions_dir / "vocab.parquet", columns=["idx"]))
    if args.max_train_sessions and len(train) > args.max_train_sessions:
        import numpy as np

        pick = np.random.default_rng(0).choice(len(train), args.max_train_sessions, replace=False)
        train = [train[i] for i in pick]
    print(f"train sessions: {len(train):,}   test sessions: {len(test):,}   songs: {vocab:,}", flush=True)

    started = time.time()
    gru = GRURecommender(args.emb_dim, args.hidden, args.lr, args.batch_size, args.max_epochs,
                         device=args.device, num_items=vocab, num_sampled=args.num_sampled, checkpoint=args.save_model).fit(train)
    train_seconds = time.time() - started
    args.save_model.parent.mkdir(parents=True, exist_ok=True)
    gru.save(args.save_model)

    hit, mrr = f"hit@{args.k}", f"mrr@{args.k}"
    gru_scores = session_scores(gru, test, args.k, args.max_test_sessions)
    markov_scores = session_scores(MarkovNext().fit(train), test, args.k, args.max_test_sessions)
    results = {
        "_setup": {"train_sessions_used": len(train), "test_sessions": len(test), "k": args.k,
                   "emb_dim": args.emb_dim, "hidden": args.hidden, "lr": args.lr, "batch_size": args.batch_size, "num_sampled": args.num_sampled,
                   "device": str(gru.device), "threads": args.threads, "train_seconds": round(train_seconds), "epochs": gru.history_},
        "gru": {m: bootstrap_ci(v) for m, v in gru_scores.items()},
        "markov": {m: bootstrap_ci(v) for m, v in markov_scores.items()},
        "gru_minus_markov": {m: paired_diff_ci(gru_scores[m], markov_scores[m]) for m in (hit, mrr)},
    }
    for name in ("gru", "markov"):
        row = "  ".join(f"{m} {r['mean']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]" for m, r in results[name].items())
        print(f"{name:<8} {row}")
    for m in (hit, mrr):
        d = results["gru_minus_markov"][m]
        print(f"gru - markov on {m}: {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
