"""All-songs plan step 9: the hybrid blend (Markov over every song + the transformer over 425,461).

    --split validation   tune the weight on the 5,000 validation sittings (Markov counted without them)
                         -> reports/open_hybrid_val.json
    --split test         score the 20,000-sitting open test sample once, at the weight chosen on
                         validation, after the predictions in docs/all_songs_plan.md are committed
                         -> reports/open_hybrid_test.json

Inputs: the transformer's parts recomputed on the laptop (data/processed/hybrid/open/), the Markov
tables, and the open sittings. Hit rate and MRR at 20, averaged per sitting, with bootstrap intervals;
differences against Markov alone and the transformer alone are paired (same sittings, same questions).

    .venv/bin/python scripts/score_open_hybrid.py --split validation
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from upnext.evaluate import bootstrap_ci, paired_diff_ci, sample_sessions
from upnext.markov_table import MarkovTable
from upnext.open_hybrid import Candidates, band_hits, markov_alone_rr
from upnext.sessions import load_sessions

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "data/processed/hybrid"
GRID = [round(w, 2) for w in np.arange(0.0, 1.0001, 0.05)]


def share_ci(sitting: np.ndarray, answers: np.ndarray, rr: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """Share of hits outside the 100,000, with a bootstrap interval over sittings."""
    n = sitting.max() + 1
    hits = np.bincount(sitting, weights=rr > 0, minlength=n)
    outside = np.bincount(sitting, weights=(rr > 0) & (answers >= 100_000), minlength=n)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        boots.append(outside[pick].sum() / hits[pick].sum())
    return {"mean": float(outside.sum() / hits.sum()), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("validation", "test"), required=True)
    args = ap.parse_args()
    t = time.time()
    if args.split == "validation":
        train = load_sessions(ROOT / "data/processed/sessions_open/train.parquet")
        sittings = [train[i] for i in np.load(H / "val_open.npy")]
        table = MarkovTable(H / "markov_tune", keep=100)
    else:
        sittings = sample_sessions(load_sessions(ROOT / "data/processed/sessions_open/test.parquet"), 20_000)
        table = MarkovTable(ROOT / "data/processed/markov_open", keep=100)
    parts = dict(np.load(H / f"open/parts_{args.split}.npz"))
    cands = Candidates(parts, sittings, table)
    markov = markov_alone_rr(sittings, MarkovTable(table_dir=(H / "markov_tune") if args.split == "validation"
                                                   else ROOT / "data/processed/markov_open"))  # keep=200, as step 7

    if args.split == "validation":
        grid = {}
        for w in GRID:
            hit, mrr = cands.per_sitting(cands.rr(w))
            grid[w] = {"hit@20": float(hit.mean()), "mrr@20": float(mrr.mean())}
        weight = max(GRID, key=lambda w: (grid[w]["hit@20"], -abs(w - 0.5)))
    else:
        val = json.loads((ROOT / "reports/open_hybrid_val.json").read_text())
        weight, grid = val["chosen_weight"], None

    rr = cands.rr(weight)
    systems = {"hybrid": rr, "markov_all": markov}
    per = {name: cands.per_sitting(x) for name, x in systems.items()}
    out = {"_setup": {"split": args.split, "sittings": len(sittings), "questions": int(cands.n),
                      "questions_with_no_usable_history": int((parts["used"] == 0).sum()),
                      "weight": weight, "candidates_per_question": round(len(cands.ids) / cands.n, 1),
                      "markov_table": "markov_tune (without the validation sittings)" if args.split == "validation"
                      else "markov_open (all open training sittings)"}}
    if grid is not None:
        out["grid"] = grid
        out["chosen_weight"] = weight
    for name, (hit, mrr) in per.items():
        out[name] = {"hit@20": bootstrap_ci(hit), "mrr@20": bootstrap_ci(mrr)}
    out["hybrid_minus_markov_all"] = {"hit@20": paired_diff_ci(per["hybrid"][0], per["markov_all"][0]),
                                      "mrr@20": paired_diff_ci(per["hybrid"][1], per["markov_all"][1])}
    t_hit, t_mrr = cands.per_sitting(cands.rr(0.0))
    out["transformer_alone_where_it_has_history"] = {"hit@20": bootstrap_ci(t_hit), "mrr@20": bootstrap_ci(t_mrr),
                                                     "_note": "w = 0; questions with no usable history use Markov alone"}
    out["by_answer"] = {name: band_hits(cands.answers, x) for name, x in systems.items()}
    out["hybrid_hits_outside_100k"] = share_ci(cands.sitting, cands.answers, rr)
    wins = (rr > 0) & (markov == 0)
    losses = (rr == 0) & (markov > 0)
    out["questions_hybrid_hits_markov_misses"] = int(wins.sum())
    out["questions_markov_hits_hybrid_misses"] = int(losses.sum())
    out["seconds"] = round(time.time() - t)
    name = "open_hybrid_val.json" if args.split == "validation" else "open_hybrid_test.json"
    (ROOT / "reports" / name).write_text(json.dumps(out, indent=2) + "\n")
    show = {k: v for k, v in out.items() if k not in ("grid",)}
    if grid is not None:
        print("weight  hit@20  mrr@20")
        for w, r in grid.items():
            print(f"{w:5.2f}  {r['hit@20']:.4f}  {r['mrr@20']:.4f}")
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    main()
