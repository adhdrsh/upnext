"""Train a neural model (GRU or transformer) on the real sittings and score it against the Markov baseline.

Both models are scored on the same random sample of test sittings, so the
difference between them gets a paired confidence interval.

Usage:
    python -m upnext.run_gru data/processed/sessions --k 20
    python -m upnext.run_sasrec data/processed/sessions --k 20      (the transformer; same flags plus its own)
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


def main(default_model: str = "gru") -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--max-test-sessions", type=int, default=20_000)
    ap.add_argument("--max-train-sessions", type=int, help="train on a random sample (for quick trials)")
    ap.add_argument("--model", choices=("gru", "sasrec"), default=default_model)
    ap.add_argument("--emb-dim", type=int, default=64, help="size of each song's vector (also the transformer's width)")
    ap.add_argument("--hidden", type=int, default=128, help="GRU only: size of the running summary")
    ap.add_argument("--layers", type=int, default=2, help="transformer only: number of attention layers")
    ap.add_argument("--heads", type=int, default=2, help="transformer only: attention heads per layer")
    ap.add_argument("--dropout", type=float, default=0.2, help="transformer only")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-epochs", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0,
                    help="starting weights, dropout and batch order; the validation sittings stay the same for every seed")
    ap.add_argument("--threads", type=int, help="limit CPU threads (2 keeps a fanless laptop from overheating)")
    ap.add_argument("--num-sampled", type=int, default=2000, help="random negatives per step; 0 = score every song")
    ap.add_argument("--max-positions", type=int, default=4000,
                    help="cap on sittings x length per batch when every song is scored (lower it for a larger vocabulary)")
    ap.add_argument("--resume", type=Path, help="training-state file: written every epoch, continued from if it exists")
    ap.add_argument("--max-hours", type=float, help="pause before an epoch that would end past this many hours")
    ap.add_argument("--skip-test", action="store_true", help="train and save only; no scoring on test sittings")
    ap.add_argument("--out", type=Path, help="default: reports/<model>.json")
    ap.add_argument("--save-model", type=Path, help="default: data/processed/models/<model>.pt")
    args = ap.parse_args()
    name = args.model
    args.out = args.out or Path(f"reports/{name}.json")
    args.save_model = args.save_model or Path(f"data/processed/models/{name}.pt")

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
    common = dict(lr=args.lr, batch_size=args.batch_size, max_epochs=args.max_epochs, device=args.device, seed=args.seed,
                  num_items=vocab, num_sampled=args.num_sampled, checkpoint=args.save_model,
                  max_positions=args.max_positions, resume=args.resume,
                  max_seconds=args.max_hours * 3600 if args.max_hours else None)
    if name == "sasrec":
        from .sasrec import SASRecRecommender

        gru = SASRecRecommender(args.emb_dim, layers=args.layers, heads=args.heads, dropout=args.dropout, **common).fit(train)
    else:
        gru = GRURecommender(args.emb_dim, args.hidden, **common).fit(train)
    train_seconds = time.time() - started
    args.save_model.parent.mkdir(parents=True, exist_ok=True)
    if not gru.finished_:
        # Paused by the time budget: the best weights so far are in the checkpoint, the full state in
        # --resume. Run the same command again (with the resume file in place) to continue.
        print(f"PAUSED after {len(gru.history_)} epochs; rerun with --resume {args.resume} to continue", flush=True)
        return
    gru.save(args.save_model)
    if args.skip_test:
        (args.out.parent).mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"_setup": {"model": name, "emb_dim": gru.emb_dim, **gru._extra_config(),
                                                   "seed": args.seed, "batch_size": args.batch_size,
                                                   "num_sampled": args.num_sampled, "max_positions": args.max_positions,
                                                   "songs": vocab, "train_sessions_used": len(train),
                                                   "device": str(gru.device), "epochs": gru.history_}}, indent=2))
        print(f"trained; test scoring skipped; saved {args.save_model} and {args.out}")
        return

    hit, mrr = f"hit@{args.k}", f"mrr@{args.k}"
    gru_scores = session_scores(gru, test, args.k, args.max_test_sessions)
    markov_scores = session_scores(MarkovNext().fit(train), test, args.k, args.max_test_sessions)
    results = {
        "_setup": {"train_sessions_used": len(train), "test_sessions": len(test), "k": args.k,
                   "model": name, "emb_dim": gru.emb_dim, "hidden": gru.hidden, **gru._extra_config(), "lr": args.lr, "seed": args.seed, "batch_size": args.batch_size, "num_sampled": args.num_sampled,
                   "device": str(gru.device), "threads": args.threads, "train_seconds": round(train_seconds), "epochs": gru.history_},
        name: {m: bootstrap_ci(v) for m, v in gru_scores.items()},
        "markov": {m: bootstrap_ci(v) for m, v in markov_scores.items()},
        f"{name}_minus_markov": {m: paired_diff_ci(gru_scores[m], markov_scores[m]) for m in (hit, mrr)},
    }
    for which in (name, "markov"):
        row = "  ".join(f"{m} {r['mean']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]" for m, r in results[which].items())
        print(f"{which:<8} {row}")
    for m in (hit, mrr):
        d = results[f"{name}_minus_markov"][m]
        print(f"{name} - markov on {m}: {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
