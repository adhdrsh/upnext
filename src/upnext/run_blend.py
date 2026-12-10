"""Blend a trained GRU with the Markov table and score all three on the same test sittings.

Steps:
  1. load the trained GRU (no training happens here)
  2. choose the blend weight on the GRU's validation sittings, using a Markov
     table that has not seen those sittings either
  3. refit Markov on all training sittings, score GRU, Markov and blend on
     the same sample of test sittings, with paired confidence intervals
  4. count how often each model is right when the other is wrong

Usage:
    python -m upnext.run_blend data/processed/sessions data/processed/models/gru_large.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .baselines import MarkovNext
from .blend import Blend, MarkovProbs, rank, tune_weight
from .evaluate import bootstrap_ci, paired_diff_ci, sample_sessions
from .gru import holdout_indices
from .sasrec import load_model
from .sessions import load_sessions


def _score(recs: np.ndarray, target: int):
    """(hit, reciprocal rank) of one answer."""
    where = np.flatnonzero(recs == target)
    return (1.0, 1.0 / (where[0] + 1)) if where.size else (0.0, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--max-test-sessions", type=int, default=20_000)
    ap.add_argument("--max-val-sessions", type=int, default=3000)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", type=Path, default=Path("reports/blend.json"))
    args = ap.parse_args()
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)

    k = args.k
    train = load_sessions(args.sessions_dir / "train.parquet")
    test = sample_sessions(load_sessions(args.sessions_dir / "test.parquet"), args.max_test_sessions)
    gru = load_model(args.model)                    # a GRU or a transformer; called `gru` below for short
    seq = gru.KIND                                  # the name it gets in the report: "gru" or "sasrec"
    print(f"train sittings: {len(train):,}   test sittings scored: {len(test):,}   model: {args.model.name}", flush=True)

    # --- choose the weight on validation -------------------------------
    started = time.time()
    train_idx, val_idx = holdout_indices(len(train))
    val = [train[i] for i in val_idx[: args.max_val_sessions]]
    markov_tuning = MarkovProbs().fit([train[i] for i in train_idx])
    by_weight = tune_weight(Blend(gru, markov_tuning), val, k)
    weight = max(by_weight, key=by_weight.get)
    for w, h in by_weight.items():
        print(f"  weight {w:.2f}  validation hit@{k} {h:.4f}{'   <- chosen' if w == weight else ''}", flush=True)
    print(f"weight chosen in {time.time() - started:.0f}s", flush=True)

    # --- score on test --------------------------------------------------
    started = time.time()
    markov = MarkovNext().fit(train)                # the baseline exactly as in the results table
    blend = Blend(gru, MarkovProbs().fit(train), weight)
    names = (seq, "markov", "blend")
    hits = {n: np.zeros(len(test)) for n in names}
    mrrs = {n: np.zeros(len(test)) for n in names}
    overlap = np.zeros((2, 2), dtype=np.int64)      # [gru hit][markov hit], counted per question
    rescued = lost = 0                              # blend right where both wrong / wrong where either right
    for i, sess in enumerate(test):
        n = len(sess) - 1
        for t, parts in enumerate(blend.parts(sess)):
            target = sess[t + 1]
            recs = {seq: parts[0][:k],              # the model's own top-k: its candidates come first, best first
                    "markov": markov.recommend(sess[: t + 1], k),
                    "blend": rank(parts, weight, k)}
            got = {}
            for name in names:
                h, r = _score(recs[name], target)
                hits[name][i] += h / n
                mrrs[name][i] += r / n
                got[name] = int(h)
            overlap[got[seq], got["markov"]] += 1
            rescued += got["blend"] and not (got[seq] or got["markov"])
            lost += (got[seq] or got["markov"]) and not got["blend"]
        if (i + 1) % 2000 == 0:
            print(f"  scored {i + 1:,} sittings ({time.time() - started:.0f}s)", flush=True)

    hit, mrr = f"hit@{k}", f"mrr@{k}"
    questions = int(overlap.sum())
    results = {
        "_setup": {"model": args.model.name, "kind": seq, "emb_dim": gru.emb_dim, "hidden": gru.hidden, "k": k,
                   "test_sessions_scored": len(test), "val_sessions_for_weight": len(val),
                   "weight": weight, "validation_hit_by_weight": by_weight},
        **{n: {hit: bootstrap_ci(hits[n]), mrr: bootstrap_ci(mrrs[n])} for n in names},
        "blend_minus_markov": {hit: paired_diff_ci(hits["blend"], hits["markov"]), mrr: paired_diff_ci(mrrs["blend"], mrrs["markov"])},
        f"blend_minus_{seq}": {hit: paired_diff_ci(hits["blend"], hits[seq]), mrr: paired_diff_ci(mrrs["blend"], mrrs[seq])},
        "per_question": {"questions": questions,
                         "both_right": int(overlap[1, 1]), "only_markov_right": int(overlap[0, 1]),
                         f"only_{seq}_right": int(overlap[1, 0]), "both_wrong": int(overlap[0, 0]),
                         "blend_right_where_both_wrong": int(rescued), "blend_wrong_where_either_right": int(lost)},
    }
    for n in names:
        print(f"{n:<8} " + "  ".join(f"{m} {r['mean']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]" for m, r in results[n].items()))
    for other in ("markov", seq):
        d = results[f"blend_minus_{other}"][hit]
        print(f"blend - {other} on {hit}: {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
    pq = results["per_question"]
    print(f"per question ({questions:,}): both right {pq['both_right'] / questions:.1%}, only Markov {pq['only_markov_right'] / questions:.1%}, "
          f"only {seq} {pq[f'only_{seq}_right'] / questions:.1%}, both wrong {pq['both_wrong'] / questions:.1%}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
