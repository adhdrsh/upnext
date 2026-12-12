"""The transformer over 425,461 songs on the open task, and what the hybrid blend needs from it
(all-songs plan, steps 8 and 9).

Two commands:

  prepare  (laptop) the files the Kaggle run needs besides the sittings:
           to_model.npy        for every open id: the transformer id it is read as (itself below 425,461,
                               else its same-name known song, else -1 = dropped from the input)
           val_open.npy        the open training sittings that hold the transformer's validation sittings
                               (the ones it never trained on): the blend is tuned on these
           markov_tune/        Markov over the open training sittings without those, for tuning
           markov_open/        Markov over all open training sittings, for test (built in step 7)

  parts    (GPU) for every question of the validation sittings and of the open test sample (20,000,
           seed 0): the transformer's top 100 songs and their probabilities, and its probability for each
           Markov follower of the last song (the blend's candidates, as blend.Blend builds them). Saved as
           .npz, so the blend can be tuned and scored on the laptop. Also scores the transformer alone.

Usage:
    python -m upnext.open_hybrid prepare --open data/processed/sessions_open --five data/processed/sessions_5 \
        --names data/processed/names --out data/processed/hybrid
    python -m upnext.open_hybrid parts --open SESSIONS_OPEN --hybrid HYBRID --model sasrec_425k.pt --out OUT
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

TRANSFORMER = 425_461
TOP = 100      # the transformer's candidates per question, as in blend.Blend
FOLLOWERS = 100  # Markov followers per song in the blend, as blend.MarkovProbs keeps
MAX_HISTORY = 50


# ---- prepare (laptop) ----------------------------------------------------------------------------

def to_model_map(open_vocab, names_dir: Path, size: int = TRANSFORMER) -> np.ndarray:
    from .open_task import same_name_map

    out = same_name_map(open_vocab, names_dir)  # known songs and same-name matches, as ids below 100,000
    out[:size] = np.arange(size)  # every song in the transformer's vocabulary is read as itself
    return out


def validation_open_sittings(five_dir: Path, open_dir: Path, max_val: int = 5000):
    """The open training sittings that hold the transformer's validation sittings.

    Both sets are cut from the same plays at the same gaps (sessions.py), so a 5+ sitting lies inside
    exactly one open sitting of the same user: the last one starting at or before it. Returns the
    open session ids, their positions in load_sessions order, and a check of the match.
    """
    import pandas as pd

    from .gru import holdout_indices

    def sittings(d):
        df = pd.read_parquet(d / "train.parquet", columns=["session_id", "user", "start_ts", "pos", "item_idx"])
        meta = df.groupby("session_id", sort=True).agg(user=("user", "first"), start_ts=("start_ts", "first"))
        songs = df.sort_values(["session_id", "pos"]).groupby("session_id", sort=True)["item_idx"].apply(np.asarray)
        return meta.reset_index(), songs

    five_meta, five_songs = sittings(five_dir)
    open_meta, open_songs = sittings(open_dir)
    _, val_idx = holdout_indices(len(five_meta), 0, 0.02, max_val)  # GRURecommender.fit's split, seed 0
    val = five_meta.iloc[val_idx].copy()
    val["order"] = np.arange(len(val))
    o = open_meta.assign(open_pos=np.arange(len(open_meta)))
    merged = pd.merge_asof(val.sort_values("start_ts"), o.sort_values("start_ts").rename(
        columns={"session_id": "open_id", "start_ts": "open_start"}), left_on="start_ts", right_on="open_start",
        by="user", direction="backward").sort_values("order")
    assert merged["open_id"].notna().all(), "a validation sitting has no open sitting"
    # The check: the open sitting's songs that the transformer knows all appear in the 5+ sitting. They
    # are usually the same songs in the same order; plays sharing a timestamp may come in another order,
    # and the open sitting may stop sooner, at 50 open plays.
    from collections import Counter

    exact = contained = 0
    for five_id, open_id in zip(merged["session_id"], merged["open_id"].astype(int)):
        a = five_songs[five_id]
        b = open_songs[open_id]
        b = b[b < TRANSFORMER]
        exact += np.array_equal(a, b)
        contained += not (Counter(b.tolist()) - Counter(a.tolist()))
    check = {"validation_sittings": len(merged), "open_sittings": int(merged["open_id"].nunique()),
             "same_songs_same_order": exact, "open_songs_all_in_the_5plus_sitting": contained}
    if contained != len(merged) or check["open_sittings"] != len(merged):
        raise ValueError(f"validation sittings do not match open sittings: {check}")
    return merged["open_id"].astype(int).to_numpy(), merged["open_pos"].astype(int).to_numpy(), check


def prepare(open_dir: Path, five_dir: Path, names_dir: Path, out: Path, markov_open: Path) -> Dict:
    import pandas as pd

    from .markov_table import build

    out.mkdir(parents=True, exist_ok=True)
    to_model = to_model_map(pd.read_parquet(open_dir / "vocab.parquet"), names_dir)
    np.save(out / "to_model.npy", to_model.astype(np.int32))
    val_ids, val_pos, check = validation_open_sittings(five_dir, open_dir)
    np.save(out / "val_open.npy", val_pos.astype(np.int64))
    tune = build(open_dir, out / "markov_tune", exclude_session_ids=val_ids)
    full = json.loads((markov_open / "markov_stats.json").read_text())
    report = {"to_model": {"read_as_themselves": TRANSFORMER, "same_name": int((to_model[TRANSFORMER:] >= 0).sum()),
                           "dropped": int((to_model < 0).sum())},
              "validation": check, "markov_tune": tune, "markov_open": full}
    (out / "prepare.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


# ---- parts (GPU) ---------------------------------------------------------------------------------

def sitting_parts(model, s: np.ndarray, to_model: np.ndarray, table, top: int = TOP):
    """Per question of one open sitting: the transformer's top songs and probabilities, and its
    probability for each of the last song's Markov followers (0 outside its vocabulary). A question
    with no usable song before it gets no transformer candidates (all its probabilities are 0)."""
    import torch

    from .gru import PAD

    mapped = to_model[s]
    used_pos = np.flatnonzero(mapped >= 0)
    seq = mapped[used_pos]
    n_before = np.searchsorted(used_pos, np.arange(len(s)))
    dev = next(model.model_.parameters()).device

    def probs_after(history):
        items = (torch.as_tensor(history, device=dev) + 1).unsqueeze(0)
        with torch.no_grad():
            scores = model.model_(items)[0]
        scores[:, PAD] = float("-inf")
        return torch.softmax(scores, dim=-1)[:, 1:]

    first = first_ids = first_p = None
    upto = min(int(n_before[1:].max()), MAX_HISTORY) if len(s) > 1 else 0
    if upto > 0:
        first = probs_after(seq[:upto])
        best = first.topk(min(top, first.shape[-1]), dim=-1)  # one call for every early question
        first_ids, first_p = best.indices.cpu().numpy().astype(np.int32), best.values.float().cpu().numpy()
    out = []
    for q in range(1, len(s)):
        c = int(n_before[q])
        f_ids = table.followers(int(s[q - 1]))[0][:FOLLOWERS]
        if c == 0:
            out.append((np.empty(0, np.int32), np.empty(0, np.float32), f_ids, np.zeros(len(f_ids), np.float32), c))
            continue
        if c <= MAX_HISTORY:
            p, t_ids, t_p = first[c - 1], first_ids[c - 1], first_p[c - 1]
        else:
            p = probs_after(seq[c - MAX_HISTORY:c])[-1]
            best = p.topk(min(top, p.shape[-1]))
            t_ids, t_p = best.indices.cpu().numpy().astype(np.int32), best.values.float().cpu().numpy()
        inside = f_ids[f_ids < p.shape[0]]
        f_p = np.zeros(len(f_ids), np.float32)
        if len(inside):
            f_p[f_ids < p.shape[0]] = p[torch.as_tensor(inside, device=dev)].float().cpu().numpy()
        out.append((t_ids, t_p, f_ids, f_p, c))
    return out


def all_parts(model, sittings: Sequence[np.ndarray], to_model, table, log_every: int = 2000) -> Dict[str, np.ndarray]:
    started = time.time()
    cols = {k: [] for k in ("sitting", "answer", "used", "top_ids", "top_p", "f_count", "f_ids", "f_p")}
    for i, s in enumerate(sittings):
        for q, (t_ids, t_p, f_ids, f_p, c) in enumerate(sitting_parts(model, s, to_model, table), 1):
            t_ids = np.pad(t_ids, (0, TOP - len(t_ids)), constant_values=-1)
            t_p = np.pad(t_p, (0, TOP - len(t_p)))
            cols["sitting"].append(i), cols["answer"].append(int(s[q])), cols["used"].append(c)
            cols["top_ids"].append(t_ids), cols["top_p"].append(t_p), cols["f_count"].append(len(f_ids))
            cols["f_ids"].append(f_ids.astype(np.int32)), cols["f_p"].append(f_p)
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1:,} of {len(sittings):,} sittings ({time.time() - started:.0f}s)", flush=True)
    return {"sitting": np.array(cols["sitting"], np.int32), "answer": np.array(cols["answer"], np.int64),
            "used": np.array(cols["used"], np.int32), "top_ids": np.stack(cols["top_ids"]).astype(np.int32),
            "top_p": np.stack(cols["top_p"]).astype(np.float32), "f_count": np.array(cols["f_count"], np.int32),
            "f_ids": np.concatenate(cols["f_ids"]) if cols["f_ids"] else np.empty(0, np.int32),
            "f_p": np.concatenate(cols["f_p"]) if cols["f_p"] else np.empty(0, np.float32)}


def transformer_alone(parts: Dict[str, np.ndarray], popular: np.ndarray, k: int = 20) -> Dict:
    """Hit rate and MRR at k of the transformer's own top k; with no usable history, the most played songs."""
    from .evaluate import bootstrap_ci

    top = parts["top_ids"][:, :k].astype(np.int64)
    empty = parts["used"] == 0
    top[empty] = popular[:k]
    match = top == parts["answer"][:, None]
    rr = np.where(match.any(1), 1.0 / (match.argmax(1) + 1), 0.0)
    sit = parts["sitting"]
    n = np.bincount(sit)
    hit = np.bincount(sit, weights=(rr > 0)) / n
    mrr = np.bincount(sit, weights=rr) / n
    a = parts["answer"]
    bands = {}
    for name, lo, hi in (("top_100k", 0, 100_000), ("100k_to_425k", 100_000, TRANSFORMER), ("beyond_425k", TRANSFORMER, None)):
        m = (a >= lo) & ((a < hi) if hi else True)
        bands[name] = {"questions": int(m.sum()), "hit": float((rr[m] > 0).mean()) if m.any() else None}
    return {"hit@20": bootstrap_ci(hit), "mrr@20": bootstrap_ci(mrr), "by_answer": bands,
            "questions": int(len(rr)), "questions_with_no_usable_history": int(empty.sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--open", type=Path, default=Path("data/processed/sessions_open"))
    p.add_argument("--five", type=Path, default=Path("data/processed/sessions_5"))
    p.add_argument("--names", type=Path, default=Path("data/processed/names"))
    p.add_argument("--markov-open", type=Path, default=Path("data/processed/markov_open"))
    p.add_argument("--out", type=Path, default=Path("data/processed/hybrid"))
    q = sub.add_parser("parts")
    q.add_argument("--open", type=Path, required=True)
    q.add_argument("--hybrid", type=Path, required=True, help="the prepare folder")
    q.add_argument("--markov-open", type=Path, help="Markov over all open training sittings (default: HYBRID/markov_open)")
    q.add_argument("--model", type=Path, required=True)
    q.add_argument("--device", default="cuda")
    q.add_argument("--max-n", type=int, default=20_000)
    q.add_argument("--max-val", type=int, help="score only this many validation sittings (for a smoke test)")
    q.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.cmd == "prepare":
        print(json.dumps(prepare(args.open, args.five, args.names, args.out, args.markov_open), indent=2))
        return

    import torch

    from .evaluate import sample_sessions
    from .markov_table import MarkovTable
    from .sasrec import load_model
    from .sessions import load_sessions

    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model(args.model, args.device)
    assert model.num_items_ == TRANSFORMER, f"expected a model over {TRANSFORMER:,} songs, got {model.num_items_:,}"
    to_model = np.load(args.hybrid / "to_model.npy").astype(np.int64)
    train = load_sessions(args.open / "train.parquet")
    val = [train[i] for i in np.load(args.hybrid / "val_open.npy")[: args.max_val]]
    test = sample_sessions(load_sessions(args.open / "test.parquet"), args.max_n)
    report = {}
    for name, sittings, table_dir in (("validation", val, args.hybrid / "markov_tune"),
                                      ("test", test, args.markov_open or args.hybrid / "markov_open")):
        t = time.time()
        table = MarkovTable(table_dir, keep=FOLLOWERS)
        parts = all_parts(model, sittings, to_model, table)
        np.savez_compressed(args.out / f"parts_{name}.npz", **parts)
        report[name] = {"sittings": len(sittings), "seconds": round(time.time() - t),
                        "transformer_alone": transformer_alone(parts, table.top_)}
        r = report[name]["transformer_alone"]
        print(f"{name}: {len(sittings):,} sittings, {r['questions']:,} questions, transformer alone hit@20 "
              f"{r['hit@20']['mean']:.4f}  ({report[name]['seconds']}s)", flush=True)
    (args.out / "open_transformer.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()


# ---- the hybrid blend (step 9, laptop) -----------------------------------------------------------

class Candidates:
    """Every question's blend candidates, flattened: built once, then ranked for any weight.

    Per question, as blend.Blend.parts orders them: the transformer's top 100, then the Markov
    followers of the last song it did not list. Markov's share of a candidate is (times it followed
    the last song) / (times anything did), 0 outside the last song's top 100 followers; the
    transformer's probability is 0 outside its vocabulary. With no usable history there are no
    transformer candidates, and with fewer than k candidates the list is filled with the most played
    songs, as Markov alone does.
    """

    def __init__(self, parts: Dict[str, np.ndarray], sittings: Sequence[np.ndarray], table, k: int = 20):
        self.k = k
        n = len(parts["answer"])
        last = np.concatenate([s[:-1] for s in sittings]).astype(np.int64)
        answers = np.concatenate([s[1:] for s in sittings]).astype(np.int64)
        if not np.array_equal(answers, parts["answer"]):
            raise ValueError("the parts do not belong to these sittings")
        f_start = np.concatenate([[0], np.cumsum(parts["f_count"])])
        q_of, ids, p_t, p_m, pad_rr = [], [], [], [], np.zeros(n)
        for q in range(n):
            t_ids, t_p = parts["top_ids"][q], parts["top_p"][q]
            keep = t_ids >= 0
            t_ids, t_p = t_ids[keep].astype(np.int64), t_p[keep]
            f_ids = parts["f_ids"][f_start[q]:f_start[q + 1]].astype(np.int64)
            f_p = parts["f_p"][f_start[q]:f_start[q + 1]]
            followers, counts = table.followers(int(last[q]))
            if not np.array_equal(followers[:len(f_ids)], f_ids):
                raise ValueError(f"question {q}: the saved followers are not this table's")
            share = counts[:len(f_ids)] / max(int(table.followed_[last[q]]), 1)
            m_for_t = np.zeros(len(t_ids))
            if len(f_ids):
                where = {int(b): i for i, b in enumerate(f_ids)}
                hit = [where.get(int(b), -1) for b in t_ids]
                m_for_t = np.array([share[i] if i >= 0 else 0.0 for i in hit])
            extra = ~np.isin(f_ids, t_ids)
            c_ids = np.concatenate([t_ids, f_ids[extra]])
            q_of.append(np.full(len(c_ids), q, np.int32))
            ids.append(c_ids)
            p_t.append(np.concatenate([t_p, f_p[extra]]))
            p_m.append(np.concatenate([m_for_t, share[extra]]))
            if len(c_ids) < k and answers[q] not in c_ids:
                seen, pos = set(c_ids.tolist()), len(c_ids)
                for song in table.top_.tolist():
                    if song in seen:
                        continue
                    pos += 1
                    if pos > k:
                        break
                    if song == answers[q]:
                        pad_rr[q] = 1.0 / pos
                        break
        self.q_of = np.concatenate(q_of)
        self.ids = np.concatenate(ids)
        self.p_t = np.concatenate(p_t).astype(np.float64)
        self.p_m = np.concatenate(p_m).astype(np.float64)
        self.n, self.answers, self.pad_rr, self.popular = n, answers, pad_rr, table.top_
        self.sitting = parts["sitting"].astype(np.int64)
        self.used = parts["used"]
        self.slot = np.arange(len(self.ids)) - np.concatenate([[0], np.cumsum(np.bincount(self.q_of, minlength=n))])[self.q_of]
        is_answer = self.ids == answers[self.q_of]
        self.answer_slot = np.full(n, -1)
        self.answer_slot[self.q_of[is_answer]] = self.slot[is_answer]

    def rr(self, weight: float) -> np.ndarray:
        """Reciprocal rank of the answer at every question (0 if outside the top k)."""
        score = weight * self.p_m + (1.0 - weight) * self.p_t
        a_slot = self.answer_slot
        has = a_slot >= 0
        a_score = np.full(self.n, np.inf)
        idx = np.flatnonzero(self.ids == self.answers[self.q_of])
        a_score[self.q_of[idx]] = score[idx]
        s_a = a_score[self.q_of]
        ahead = (score > s_a) | ((score == s_a) & (self.slot < a_slot[self.q_of]))  # stable order breaks ties
        rank = np.bincount(self.q_of, weights=ahead, minlength=self.n) + 1
        out = np.where(has & (rank <= self.k), 1.0 / rank, 0.0)
        return np.where(has, out, self.pad_rr)

    def top(self, q: int, weight: float):
        """(the top k songs of question q, best first; the blended score of every candidate, by song)."""
        from .baselines import _pad

        lo, hi = np.searchsorted(self.q_of, [q, q + 1])
        ids = self.ids[lo:hi]
        score = weight * self.p_m[lo:hi] + (1.0 - weight) * self.p_t[lo:hi]
        best = ids[np.argsort(-score, kind="stable")[:self.k]]
        return _pad(best, self.popular, self.k), dict(zip(ids.tolist(), score.tolist()))

    def per_sitting(self, rr: np.ndarray):
        n = np.bincount(self.sitting)
        return np.bincount(self.sitting, weights=rr > 0) / n, np.bincount(self.sitting, weights=rr) / n


def markov_alone_rr(sittings: Sequence[np.ndarray], table, k: int = 20) -> np.ndarray:
    out = []
    for s in sittings:
        for q in range(1, len(s)):
            recs = table.recommend(s[:q], k)
            where = np.flatnonzero(recs == s[q])
            out.append(1.0 / (where[0] + 1) if where.size else 0.0)
    return np.array(out)


BANDS = (("top_100k", 0, 100_000), ("100k_to_425k", 100_000, TRANSFORMER), ("beyond_425k", TRANSFORMER, None))


def band_hits(answers: np.ndarray, rr: np.ndarray) -> Dict:
    out = {}
    for name, lo, hi in BANDS:
        m = (answers >= lo) & ((answers < hi) if hi else True)
        out[name] = {"questions": int(m.sum()), "hit": float((rr[m] > 0).mean())}
    hits = answers[rr > 0]
    out["hits"] = int(len(hits))
    out["hits_outside_100k"] = float(np.mean(hits >= 100_000))
    out["hits_outside_425k"] = float(np.mean(hits >= TRANSFORMER))
    return out
