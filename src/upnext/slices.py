"""Slice analysis: for which predictions, sittings and listeners does each model work?

Every prediction ("question") in the scored test sittings becomes one row:
which sitting it belongs to, what the right answer was, and whether each
model had it in its top k. Each row is then tagged with labels, for example
"the right answer is a rarely played song", and the models are compared
inside each label.

Scoring inside a slice follows the main tables: each sitting gets one score,
the share of its questions IN THE SLICE that the model got right, and the
confidence interval resamples sittings. A sitting with no question in the
slice is left out of that slice.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

from .evaluate import bootstrap_ci, paired_diff_ci

MODELS = ("gru", "markov", "blend")


def load_sessions_with_meta(path) -> pd.DataFrame:
    """One row per sitting, in the same order as `sessions.load_sessions`: user, start_ts, items."""
    df = pd.read_parquet(path).sort_values(["session_id", "pos"])
    bounds = np.flatnonzero(np.diff(df["session_id"].to_numpy())) + 1
    first = np.concatenate([[0], bounds])
    out = pd.DataFrame({"session_id": df["session_id"].to_numpy()[first], "user": df["user"].to_numpy()[first],
                        "start_ts": df["start_ts"].to_numpy()[first],
                        "items": np.split(df["item_idx"].to_numpy(dtype=np.int64), bounds)})
    return out[out["items"].map(len) >= 2].reset_index(drop=True)


def sample_rows(meta: pd.DataFrame, max_sessions: int, seed: int = 0) -> pd.DataFrame:
    """The same random sample as `evaluate.sample_sessions`, applied to the metadata table."""
    if max_sessions is not None and len(meta) > max_sessions:
        pick = np.random.default_rng(seed).choice(len(meta), max_sessions, replace=False)
        meta = meta.iloc[pick]
    return meta.reset_index(drop=True)


def fresh_rows(meta: pd.DataFrame, used: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """The sittings `sample_rows(meta, used, seed)` did not pick, in file order: `evaluate.fresh_sessions` for this table."""
    if len(meta) <= used:
        return meta.iloc[:0].reset_index(drop=True)
    picked = np.zeros(len(meta), dtype=bool)
    picked[np.random.default_rng(seed).choice(len(meta), used, replace=False)] = True
    return meta[~picked].reset_index(drop=True)


def question_outcomes(blend, markov, sessions: Sequence[np.ndarray], weight: float, k: int = 20,
                      progress_every: int = 0, seq: str = "gru") -> pd.DataFrame:
    """One row per question: sitting number, position, last song, right answer, and a 0/1 hit per model.

    `seq` names the column of the sequence model inside the blend: "gru" or "sasrec".
    """
    models = (seq, "markov", "blend")
    from .blend import rank

    rows: Dict[str, List] = {c: [] for c in ("sitting", "t", "last", "target", *models)}
    for i, sess in enumerate(sessions):
        for t, parts in enumerate(blend.parts(sess)):
            target = sess[t + 1]
            recs = {seq: parts[0][:k], "markov": markov.recommend(sess[: t + 1], k), "blend": rank(parts, weight, k)}
            rows["sitting"].append(i)
            rows["t"].append(t)
            rows["last"].append(int(sess[t]))
            rows["target"].append(int(target))
            for name in models:
                rows[name].append(int(target in recs[name]))
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  scored {i + 1:,} sittings", flush=True)
    return pd.DataFrame(rows)


def _bucket(values, edges: Sequence[float], labels: Sequence[str]) -> np.ndarray:
    """Label each value by the bucket it falls in; bucket i is edges[i-1] <= value < edges[i]."""
    return np.asarray(labels, dtype=object)[np.searchsorted(np.asarray(edges), np.asarray(values), side="right")]


def tag_questions(q: pd.DataFrame, sittings: pd.DataFrame, train: pd.DataFrame, num_items: int) -> pd.DataFrame:
    """Add the slice labels to the question table.

    q         output of `question_outcomes`
    sittings  the scored test sittings (row number = q.sitting): user, items
    train     training plays, one row per play: session_id, user, item_idx
    num_items vocabulary size; song ids are popularity ranks (0 = most played in training)
    """
    q = q.copy()
    items = sittings["items"].to_list()
    user = sittings["user"].to_numpy()[q["sitting"].to_numpy()]

    # --- about the right answer ------------------------------------------
    q["answer popularity"] = _bucket(q["target"], [1_000, 10_000],
                                     ["top 1,000 songs", "ranks 1,001 to 10,000", "ranks 10,001 and below"])
    tr_items = train["item_idx"].to_numpy(dtype=np.int64)
    same = train["session_id"].to_numpy()[:-1] == train["session_id"].to_numpy()[1:]
    seen_pairs = np.unique(tr_items[:-1][same] * num_items + tr_items[1:][same])
    pair = q["last"].to_numpy(dtype=np.int64) * num_items + q["target"].to_numpy(dtype=np.int64)
    q["pair seen in training"] = np.where(np.isin(pair, seen_pairs), "yes: this song followed the last one before",
                                          "no: never seen in that order")
    q["answer already played this sitting"] = [
        "yes (a replay)" if tgt in items[s][: t + 1] else "no (new to the sitting)"
        for s, t, tgt in zip(q["sitting"], q["t"], q["target"])]

    # --- about the listener ----------------------------------------------
    users = train["user"].astype("category")
    user_codes = dict(zip(users.cat.categories, range(len(users.cat.categories))))
    played = np.unique(users.cat.codes.to_numpy(dtype=np.int64) * num_items + tr_items)
    code = np.array([user_codes.get(u, -1) for u in user], dtype=np.int64)
    known = np.isin(code * num_items + q["target"].to_numpy(dtype=np.int64), played) & (code >= 0)
    q["listener played the answer in training"] = np.where(known, "yes (a song they return to)", "no (new to them)")

    per_user = train.groupby("user").agg(n_sittings=("session_id", "nunique"), plays=("item_idx", "size"),
                                         head=("item_idx", lambda x: float((x < 10_000).mean())))
    n_sittings = per_user["n_sittings"].reindex(user).fillna(0).to_numpy()
    q["listener's training sittings"] = _bucket(n_sittings, [1, 10, 30], ["none (new listener)", "1 to 9", "10 to 29", "30 or more"])

    head = per_user["head"].where(per_user["plays"] >= 20).reindex(user).to_numpy()
    per_sitting_head = pd.Series(head).groupby(q["sitting"].to_numpy()).first().dropna()
    lo, hi = per_sitting_head.quantile([1 / 3, 2 / 3]) if len(per_sitting_head) else (0.0, 1.0)
    taste = _bucket(np.nan_to_num(head, nan=0.0), [lo, hi], ["niche third", "middle third", "mainstream third"])
    q["listener taste"] = np.where(np.isnan(head), "(under 20 training plays)", taste)
    q.attrs["taste_cuts"] = (float(lo), float(hi))

    # --- about the sitting -------------------------------------------------
    q["songs heard so far"] = _bucket(q["t"] + 1, [2, 5, 10], ["1", "2 to 4", "5 to 9", "10 or more"])
    length = np.array([len(s) for s in items])[q["sitting"].to_numpy()]
    q["sitting length"] = _bucket(length, [4, 10, 25], ["2 to 3", "4 to 9", "10 to 24", "25 to 50"])
    return q


SLICES = ("answer popularity", "pair seen in training", "answer already played this sitting",
          "listener played the answer in training", "listener's training sittings", "listener taste",
          "songs heard so far", "sitting length")


def slice_table(q: pd.DataFrame, column: str, seq: str = "gru") -> List[dict]:
    """Per label of `column`: each model's hit rate and the blend-minus-Markov gap, with intervals."""
    models = (seq, "markov", "blend")
    out = []
    for label, part in q.groupby(column, sort=False):
        per_sitting = part.groupby("sitting")[list(models)].mean()   # one score per sitting, as in the main tables
        row = {"label": label, "questions": int(len(part)), "sittings": int(len(per_sitting))}
        for name in models:
            row[name] = bootstrap_ci(per_sitting[name].to_numpy())
        row["blend_minus_markov"] = paired_diff_ci(per_sitting["blend"].to_numpy(), per_sitting["markov"].to_numpy())
        row[f"{seq}_minus_markov"] = paired_diff_ci(per_sitting[seq].to_numpy(), per_sitting["markov"].to_numpy())
        out.append(row)
    return sorted(out, key=lambda r: str(r["label"]))
