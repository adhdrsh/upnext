"""Is a stand-in better than dropping an unknown song? (all-songs plan, step 3)

The questions are exactly the study's: in each sitting, predict every known song after the first
from the songs before it. What changes is the history the systems see when a sitting also held
songs outside the 100,000 (kept in place by context.py):

  drop         unknown songs are removed (what the study and the service do today)
  name         unknown songs whose name matches a known song become that song; the rest are removed
  artist       as name, and the rest by a known artist become the artist's most played known song
  artist_mean  as artist, but the transformer reads the average song vector of all the artist's
               known songs instead (Markov, which needs one song, still uses the most played)

Unknown songs are resolved with resolve.py's rules, from the training window's name index only.
As in the service, a history is cut to its last 50 songs. Systems: Markov (last song), the
transformer, and their blend at the service's weight.

"drop" must reproduce the existing validation score exactly; the script checks that.

Usage:
    python -m upnext.standin data/processed/sessions data/processed/context data/processed/names \
        data/processed/models/sasrec_128.pt --blend-report reports/blend_sasrec.json --out reports/standin_val.json
    (add --split test --out reports/standin_test.json for the one test run, after its predictions are committed)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

RULES = ("drop", "name", "artist", "artist_mean")
SYSTEMS = ("markov", "transformer", "blend")
MAX_HISTORY = 50


def resolved(idx: np.ndarray, rule_of: Sequence[Optional[str]], standin: np.ndarray, rule: str):
    """The history a rule gives one sitting.

    idx: each play's song index, -1 where unknown; rule_of / standin: for unknown plays, the resolver's
    rule and song. Returns (songs, kind, which): kind is 0 for a known song, 1 for a same-name match,
    2 for an artist stand-in; which[j] is the play each song came from.
    """
    keep_name = rule != "drop"
    keep_artist = rule in ("artist", "artist_mean")
    songs, kind, which = [], [], []
    for j, s in enumerate(idx):
        if s >= 0:
            songs.append(s), kind.append(0), which.append(j)
        elif rule_of[j] == "same name" and keep_name:
            songs.append(standin[j]), kind.append(1), which.append(j)
        elif rule_of[j] == "artist" and keep_artist:
            songs.append(standin[j]), kind.append(2), which.append(j)
    return np.array(songs, dtype=np.int64), np.array(kind, dtype=np.int8), np.array(which, dtype=np.int64)


def transformer_probs(model, seq: np.ndarray, replace_mask=None, replace_vecs=None):
    """Probability of every song next after each prefix of `seq`: (len(seq), num_items), one causal
    pass, as GRURecommender.probabilities_all computes it. Where replace_mask is True, the input song
    vector is replace_vecs' row instead."""
    import torch

    from .gru import PAD

    items = (torch.as_tensor(seq) + 1).unsqueeze(0)
    replace = None
    if replace_mask is not None:
        replace = (torch.as_tensor(replace_mask).unsqueeze(0), replace_vecs.unsqueeze(0))
    with torch.no_grad():
        scores = model.model_.output(model.model_.states(items, replace))[0]
    scores[:, PAD] = float("-inf")
    return torch.softmax(scores, dim=-1)[:, 1:]


def blend_parts(probs, markov_probs, last: int, top: int = 100):
    """As serve.Recommender._parts: the transformer's top songs plus Markov's followers of `last`."""
    best = probs.topk(min(top, probs.shape[0]))
    g_ids, g_p = best.indices.numpy(), best.values.numpy()
    m_ids, m_p = markov_probs.lookup(last)
    if m_ids.size == 0:
        return g_ids, g_p, np.zeros(len(g_ids), dtype=np.float32)
    pos = np.minimum(np.searchsorted(m_ids, g_ids), len(m_ids) - 1)
    m_for_g = np.where(m_ids[pos] == g_ids, m_p[pos], 0.0).astype(np.float32)
    extra = ~np.isin(m_ids, g_ids)
    return (np.concatenate([g_ids, m_ids[extra]]), np.concatenate([g_p, probs[m_ids[extra]].numpy()]),
            np.concatenate([m_for_g, m_p[extra]]))


def score_sitting(idx, rule_of, standin, artist_vec, rule, model, markov, markov_probs, weight, k=20):
    """One row per question: hit and reciprocal rank for each system, and how the history differs."""
    import torch

    from .blend import rank

    songs, kind, which = resolved(idx, rule_of, standin, rule)
    questions = np.flatnonzero(kind == 0)[1:]  # every known song after the first, as in the study

    def vectors(lo, hi):
        if rule != "artist_mean" or not (kind[lo:hi] == 2).any():
            return None, None
        mask = kind[lo:hi] == 2
        vecs = model.model_.embedding.weight[torch.as_tensor(songs[lo:hi] + 1)].detach().clone()
        for j in np.flatnonzero(mask):
            vecs[j] = artist_vec[int(which[lo + j])]
        return mask, vecs

    # Questions within the first 50 songs share one pass over the start of the sitting, exactly as the
    # study scored them; a later question gets its own pass over its last 50 songs.
    early = questions[questions <= MAX_HISTORY]
    first = transformer_probs(model, songs[:early[-1]], *vectors(0, early[-1])) if early.size else None
    rows = []
    for q in questions:
        lo = max(0, q - MAX_HISTORY)
        history, hk = songs[lo:q], kind[lo:q]
        probs = first[q - 1] if q <= MAX_HISTORY else transformer_probs(model, history, *vectors(lo, q))[-1]
        target = songs[q]
        recs = {
            "markov": markov.recommend(history, k),
            "transformer": probs.topk(k).indices.numpy(),
            "blend": rank(blend_parts(probs, markov_probs, int(history[-1])), weight, k),
        }
        row = {"standins": int((hk > 0).sum()), "last_is_standin": bool(hk[-1] > 0),
               "unknown_right_before": bool(idx[which[q] - 1] < 0) if which[q] > 0 else False}
        for system, r in recs.items():
            where = np.flatnonzero(np.asarray(r) == target)
            row[f"{system}_hit"] = float(where.size > 0)
            row[f"{system}_rr"] = 1.0 / (where[0] + 1) if where.size else 0.0
        rows.append(row)
    return rows


def load_sittings(sessions_dir: Path, context_dir: Path, split: str = "validation", max_n: Optional[int] = None):
    """The sittings to score, with their unknown plays in place, and the training sittings Markov is fit on.

    validation: the sittings the blend weight was tuned on (holdout_indices), Markov fit on the rest.
    test: the study's 20,000-sitting test sample (sample_sessions), Markov fit on all training sittings.
    """
    import duckdb
    import pandas as pd

    from .gru import holdout_indices
    from .sessions import load_sessions

    train = load_sessions(sessions_dir / "train.parquet")
    if split == "validation":
        train_idx, pick = holdout_indices(len(train))
        fit_on, source, sittings = [train[i] for i in train_idx], "train", train
        if max_n is not None:
            pick = pick[:max_n]
    elif split == "test":
        sittings = load_sessions(sessions_dir / "test.parquet")
        n = max_n or 20_000
        pick = (np.random.default_rng(0).choice(len(sittings), n, replace=False) if len(sittings) > n
                else np.arange(len(sittings)))  # exactly sample_sessions(test, n)
        fit_on, source = train, "test"
    else:
        raise ValueError(split)
    con = duckdb.connect()
    ids = con.execute("SELECT DISTINCT session_id FROM read_parquet(?) ORDER BY 1",
                      [str(sessions_dir / f"{source}.parquet")]).df()["session_id"].to_numpy()
    assert len(ids) == len(sittings)
    want = ids[pick]
    con.register("want", pd.DataFrame({"session_id": want}))
    df = con.execute(
        "SELECT session_id, coalesce(idx, -1) AS idx, item FROM read_parquet(?) JOIN want USING (session_id) "
        "ORDER BY session_id, ts, pos NULLS FIRST", [str(context_dir / f"{source}.parquet")]).df()
    by_id = {sid: g for sid, g in df.groupby("session_id", sort=False)}
    out = []
    for sid, i in zip(want, pick):
        g = by_id[sid]
        idx = g["idx"].to_numpy(dtype=np.int64)
        if not np.array_equal(idx[idx >= 0], sittings[i]):
            raise ValueError(f"sitting {sid}: context does not match {source}.parquet")
        out.append((idx, g["item"].tolist()))
    return fit_on, out


def summarise(rows_by_sitting: List[List[Dict]]) -> Dict:
    """Per-sitting means (as the study scores), and question-level means where the history changed."""
    import pandas as pd

    out = {}
    per = {f"{s}_{m}": np.array([np.mean([r[f"{s}_{m}"] for r in rows]) for rows in rows_by_sitting])
           for s in SYSTEMS for m in ("hit", "rr")}
    out["per_sitting"] = per
    q = pd.DataFrame([r for rows in rows_by_sitting for r in rows])
    out["questions"] = q
    return out


def main() -> None:
    import pandas as pd
    import torch

    from .baselines import MarkovNext
    from .blend import MarkovProbs
    from .evaluate import bootstrap_ci, paired_diff_ci
    from .resolve import Resolver
    from .sasrec import load_model

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("context_dir", type=Path)
    ap.add_argument("names_dir", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--blend-report", type=Path, required=True)
    ap.add_argument("--split", choices=("validation", "test"), default="validation")
    ap.add_argument("--max-n", type=int, help="score only this many sittings (default: 5,000 validation, 20,000 test)")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("reports/standin_val.json"))
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    started = time.time()

    setup = json.loads(args.blend_report.read_text())["_setup"]
    assert setup["model"] == args.model.name, f"{args.blend_report} was tuned for {setup['model']}"
    weight = setup["weight"]
    model = load_model(args.model)
    fit_on, val = load_sittings(args.sessions_dir, args.context_dir, args.split, args.max_n)
    markov, markov_probs = MarkovNext().fit(fit_on), MarkovProbs().fit(fit_on)
    print(f"{len(val):,} {args.split} sittings, models ready in {time.time() - started:.0f}s", flush=True)

    # Resolve every unknown play in these sittings, by the training window's name index.
    res = Resolver(args.names_dir)
    table = res.rules_for_all_recordings()
    unknown_items = {it for idx, items in val for s, it in zip(idx, items) if s < 0}
    table = table[table["item"].isin(unknown_items)].set_index("item")
    emb = model.model_.embedding.weight.detach()
    artist_keys = sorted(set(table.loc[table["rule"] == "artist", "artist_key"]))
    artist_mean = {}
    if artist_keys:
        res.con.register("ak", pd.DataFrame({"artist_key": artist_keys}))
        for ak, songs in res.con.execute(
                "SELECT artist_key, list(idx) FROM artists JOIN ak USING (artist_key) GROUP BY 1").fetchall():
            artist_mean[ak] = emb[torch.as_tensor(np.array(songs, dtype=np.int64) + 1)].mean(dim=0)
    prepared = []
    plays_by_rule = {"known": 0, "same name": 0, "artist": 0, "unknown": 0}
    for idx, items in val:
        rule_of, standin, vec = [], np.full(len(idx), -1, dtype=np.int64), {}
        for j, (s, it) in enumerate(zip(idx, items)):
            if s >= 0:
                rule_of.append("known")
            elif it in table.index:
                r = table.loc[it]
                rule_of.append(r["rule"])
                if r["rule"] != "unknown":
                    standin[j] = int(r["idx"])
                if r["rule"] == "artist":
                    vec[j] = artist_mean[r["artist_key"]]
            else:
                rule_of.append("unknown")
            plays_by_rule[rule_of[-1]] += 1
        prepared.append((idx, rule_of, standin, vec))
    print(f"plays by rule: {plays_by_rule}  ({time.time() - started:.0f}s)", flush=True)

    report = {"_setup": {"model": args.model.name, "weight": weight, "k": args.k, "split": args.split, "sittings": len(val),
                         "max_history": MAX_HISTORY, "plays_by_rule": plays_by_rule}}
    per_sitting, questions = {}, {}
    for rule in RULES:
        t = time.time()
        rows = [score_sitting(idx, rule_of, standin, vec, rule, model, markov, markov_probs, weight, args.k)
                for idx, rule_of, standin, vec in prepared]
        s = summarise(rows)
        per_sitting[rule], questions[rule] = s["per_sitting"], s["questions"]
        print(f"{rule:12} " + "  ".join(f"{sy} {per_sitting[rule][sy + '_hit'].mean():.4f}" for sy in SYSTEMS)
              + f"   ({time.time() - t:.0f}s)", flush=True)

    # The check: "drop" is the study's own score for the blend: on validation at this weight, on test
    # the blend report's test score.
    if args.split == "validation":
        expected = setup.get("validation_hit_by_weight", {}).get(f"{weight:.1f}")
    else:
        expected = json.loads(args.blend_report.read_text())["blend"]["hit@20"]["mean"]
    got = float(per_sitting["drop"]["blend_hit"].mean())
    report["_check"] = {"drop_blend_hit": got, "blend_report_says": expected,
                        "equal": expected is not None and abs(got - expected) < 1e-9}

    changed = questions["artist"]["standins"].to_numpy() > 0  # same questions in every rule
    report["_setup"]["questions"] = int(len(changed))
    report["_setup"]["questions_with_a_standin_in_history"] = int(changed.sum())
    report["_setup"]["questions_right_after_an_unknown_play"] = int(questions["drop"]["unknown_right_before"].sum())
    after = questions["drop"]["unknown_right_before"].to_numpy()
    for rule in RULES:
        entry = {}
        for sy in SYSTEMS:
            for m in ("hit", "rr"):
                key = f"{sy}_{m}"
                e = {"all": bootstrap_ci(per_sitting[rule][key])}
                if rule != "drop":
                    e["minus_drop"] = paired_diff_ci(per_sitting[rule][key], per_sitting["drop"][key])
                e["questions_right_after_an_unknown_play"] = float(questions[rule][key].to_numpy()[after].mean())
                e["questions_with_a_standin_in_history"] = float(questions[rule][key].to_numpy()[changed].mean())
                entry[key] = e
        report[rule] = entry
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["_check"]), f"\nsaved {args.out} in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
