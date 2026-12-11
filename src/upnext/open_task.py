"""The open task: predict the next song among every song heard in training (all-songs plan, step 6).

The open sittings (sessions.py --min-plays 1) keep every play whose song was heard in training, so an
answer can be any of 2,126,029 songs. Ids are shared: open ids below 100,000 are today's known songs,
below 425,461 the transformer's (scripts/check_vocab_alignment.py).

Questions are as in the study: every song after the first in a sitting, scored by hit rate and MRR at
20, averaged per sitting. A fixed random 20,000 open test sittings (seed 0) are scored.

This module reports:
  ceilings        the share of answers a system limited to the first n songs could get at best
  starting point  today's systems, unchanged and at 100,000 songs, as the service runs them: each song
                  of the history is used if known, replaced by its same-name match if it has one,
                  otherwise dropped (all-songs plan Part 1); the last 50 used songs count; with none,
                  the most played songs. An answer outside the 100,000 is always a miss.

Usage:
    python -m upnext.open_task data/processed/sessions_open data/processed/sessions data/processed/names \
        data/processed/models/sasrec_128.pt --blend-report reports/blend_sasrec.json --out reports/open_start.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

KNOWN = 100_000
TRANSFORMER = 425_461
SYSTEMS = ("markov", "transformer", "blend")
MAX_HISTORY = 50
BANDS = (("top_100k", 0, KNOWN), ("100k_to_425k", KNOWN, TRANSFORMER), ("beyond_425k", TRANSFORMER, None))


def same_name_map(open_vocab, names_dir: Path) -> np.ndarray:
    """For every open id: the known song (id < 100,000) it is used as, or -1 if it is dropped."""
    from .resolve import Resolver

    table = Resolver(names_dir).rules_for_all_recordings()
    use = table[table["rule"].isin(["known", "same name"])].set_index("item")["idx"]
    out = np.full(len(open_vocab), -1, dtype=np.int64)
    items = open_vocab.sort_values("idx")["item"]
    found = items.map(use)
    ok = found.notna().to_numpy()
    out[ok] = found[ok].astype(np.int64).to_numpy()
    assert (out[:KNOWN] == np.arange(KNOWN)).all(), "a known song must map to itself"
    return out


def ceilings(sittings: Sequence[np.ndarray]) -> Dict[str, float]:
    """Per-sitting mean share of answers below each vocabulary size: the best hit rate a system limited
    to those songs could reach, at any k."""
    out = {}
    for name, n in (("100k", KNOWN), ("425k", TRANSFORMER)):
        out[name] = float(np.mean([np.mean(s[1:] < n) for s in sittings]))
    out["all"] = 1.0  # every answer in an open sitting is a song heard in training
    return out


def score_sitting(s: np.ndarray, to_known: np.ndarray, model, markov, markov_probs, weight: float, popular,
                  k: int = 20) -> List[Dict]:
    """One row per question: the answer's id and each system's reciprocal rank (0 for a miss)."""
    import torch

    from .blend import rank
    from .standin import blend_parts, transformer_probs

    mapped = to_known[s]
    used_pos = np.flatnonzero(mapped >= 0)  # plays the systems can read
    seq = mapped[used_pos]
    n_before = np.searchsorted(used_pos, np.arange(len(s)))  # used songs before each position
    first = None
    if len(seq) and n_before[1:].max() > 0:
        upto = min(int(n_before[1:].max()), MAX_HISTORY)
        first = transformer_probs(model, seq[:upto])
    rows = []
    for q in range(1, len(s)):
        answer, c = int(s[q]), int(n_before[q])
        row = {"answer": answer, "used": c}
        if answer >= KNOWN:
            row.update({f"{sy}_rr": 0.0 for sy in SYSTEMS})
            rows.append(row)
            continue
        if c == 0:
            recs = {sy: popular[:k] for sy in SYSTEMS}
        else:
            lo = max(0, c - MAX_HISTORY)
            history = seq[lo:c]
            probs = first[c - 1] if c <= MAX_HISTORY else transformer_probs(model, history)[-1]
            recs = {"markov": markov.recommend(history, k), "transformer": probs.topk(k).indices.numpy(),
                    "blend": rank(blend_parts(probs, markov_probs, int(history[-1])), weight, k)}
        for sy, r in recs.items():
            where = np.flatnonzero(np.asarray(r) == answer)
            row[f"{sy}_rr"] = 1.0 / (where[0] + 1) if where.size else 0.0
        rows.append(row)
    return rows


def score_lookup(s: np.ndarray, systems: Dict, k: int = 20) -> List[Dict]:
    """Rows as score_sitting gives, for systems that read open ids directly (recommend(prefix, k))."""
    rows = []
    for q in range(1, len(s)):
        row = {"answer": int(s[q]), "used": q}
        for name, model in systems.items():
            where = np.flatnonzero(np.asarray(model.recommend(s[:q], k)) == s[q])
            row[f"{name}_rr"] = 1.0 / (where[0] + 1) if where.size else 0.0
        rows.append(row)
    return rows


def summarise(rows_by_sitting: List[List[Dict]], systems: Sequence[str] = SYSTEMS) -> Dict:
    from .evaluate import bootstrap_ci

    out = {}
    for sy in systems:
        rr = [np.array([r[f"{sy}_rr"] for r in rows]) for rows in rows_by_sitting]
        out[sy] = {"hit@20": bootstrap_ci(np.array([np.mean(x > 0) for x in rr])),
                   "mrr@20": bootstrap_ci(np.array([np.mean(x) for x in rr]))}
    flat = [r for rows in rows_by_sitting for r in rows]
    answers = np.array([r["answer"] for r in flat])
    bands = {}
    for name, lo, hi in BANDS:
        m = (answers >= lo) & (answers < hi if hi is not None else True)
        bands[name] = {"questions": int(m.sum()), "share": float(m.mean()),
                       **{f"{sy}_hit": float(np.mean([flat[i][f"{sy}_rr"] > 0 for i in np.flatnonzero(m)]))
                          if m.any() else None for sy in systems}}
    out["by_answer"] = bands
    out["questions"] = len(flat)
    out["questions_with_no_usable_history"] = int(sum(r["used"] == 0 for r in flat))
    return out


def unseen_test_plays(listens_dir: Path, sessions_dir: Path, since: int, until: int) -> Dict:
    """Test-period plays with a recording id whose song was never heard in training: outside every
    vocabulary, so outside the open task too."""
    import duckdb

    split = json.loads((sessions_dir / "session_stats.json").read_text())["split_ts"]
    total, unseen = duckdb.connect().execute(
        f"""SELECT count(*), count(*) FILTER (v.item IS NULL)
            FROM (SELECT DISTINCT "user", ts, recording_mbid AS item FROM read_parquet(?)
                  WHERE recording_mbid IS NOT NULL AND ts >= {split} AND ts >= {since} AND ts < {until}) p
            LEFT JOIN read_parquet(?) v USING (item)""",
        [str(listens_dir / "*.parquet"), str(sessions_dir / "vocab.parquet")]).fetchone()
    return {"test_plays_with_id": total, "song_never_heard_in_training": unseen, "share": unseen / total}


def main() -> None:
    import pandas as pd
    import torch

    from .baselines import MarkovNext
    from .blend import MarkovProbs
    from .evaluate import sample_sessions
    from .sasrec import load_model
    from .sessions import _date, load_sessions

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("open_dir", type=Path)
    ap.add_argument("today_dir", type=Path, help="today's sittings: what the unchanged systems are fitted on")
    ap.add_argument("names_dir", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--blend-report", type=Path, required=True)
    ap.add_argument("--listens", type=Path, default=Path("data/processed/listens"))
    ap.add_argument("--since", type=_date, default=_date("2026-11-22"))
    ap.add_argument("--until", type=_date, default=_date("2026-12-07"))
    ap.add_argument("--max-n", type=int, default=20_000)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("reports/open_start.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()

    setup = json.loads(args.blend_report.read_text())["_setup"]
    assert setup["model"] == args.model.name
    weight = setup["weight"]
    test = sample_sessions(load_sessions(args.open_dir / "test.parquet"), args.max_n)
    train = load_sessions(args.today_dir / "train.parquet")
    model = load_model(args.model)
    markov, markov_probs = MarkovNext().fit(train), MarkovProbs().fit(train)
    to_known = same_name_map(pd.read_parquet(args.open_dir / "vocab.parquet"), args.names_dir)
    print(f"{len(test):,} open test sittings; ready in {time.time() - started:.0f}s", flush=True)

    report = {"_setup": {"open_sittings": str(args.open_dir), "sample": len(test), "seed": 0, "k": args.k,
                         "model": args.model.name, "weight": weight, "max_history": MAX_HISTORY,
                         "open_ids_used_as_known": int((to_known >= 0).sum()),
                         "open_ids_outside_100k_used_by_same_name": int((to_known[KNOWN:] >= 0).sum())}}
    report["ceilings"] = ceilings(test)
    report["outside_the_open_task"] = unseen_test_plays(args.listens, args.open_dir, args.since, args.until)
    print("ceilings", report["ceilings"], flush=True)
    rows = []
    for i, s in enumerate(test):
        rows.append(score_sitting(s, to_known, model, markov, markov_probs, weight, markov.pop_.top_, args.k))
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1:,} sittings ({time.time() - started:.0f}s)", flush=True)
    report["starting_point"] = summarise(rows)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({sy: report["starting_point"][sy]["hit@20"]["mean"] for sy in SYSTEMS}),
          f"\nsaved {args.out} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
