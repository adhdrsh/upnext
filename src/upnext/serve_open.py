"""The open service (all-songs plan step 10): any song heard in training in, any song heard in training out.

Three systems, each ranked exactly as the open-task evaluation ranked it (open_hybrid.py,
scripts/score_open_hybrid.py, scripts/score_open_markov.py):
  blend        the hybrid: weight * Markov share + (1 - weight) * transformer probability over the
               transformer's top 100 and the last song's top 100 Markov followers (open_hybrid.Candidates).
               The weight is the one chosen on validation (reports/open_hybrid_val.json).
  markov       Markov over every song heard in training (markov_table.MarkovTable), padded with popularity
  transformer  the transformer over the 425,461 songs with 5+ plays, alone

The hybrid was chosen for the service on validation: hit@20 0.344 against 0.323 for Markov over every
song (it then scored 0.307 against 0.287 on the open test sample). check_serve_open.py confirms on test
prefixes that the service's lists are the evaluation's.

History items resolve by resolve.OpenResolver: a song heard in training is used as itself, a song
whose name matches one is replaced by it, anything else is skipped. The transformer reads a used song
as itself if it is among its 425,461, else by a same-name match among the known songs (to_model.npy),
else not at all; Markov reads every used song.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .serve import MAX_HISTORY, NOTES, RULE_NAMES, SYSTEMS, USED, Item, Recommender

TOP = 100        # the transformer's candidates, as in the evaluation
FOLLOWERS = 100  # Markov followers in the blend, as in the evaluation
OPEN_NOTES = dict(NOTES, **{
    "same name": "not a recording heard in training, but its name matches one, which is used",
    "artist only": "the artist was heard in training, but standing one of their songs in made recommendations "
                   "worse, so it is skipped",
    "unknown": "not a song or artist heard in training, so it is skipped",
})


class OpenRecommender(Recommender):
    def __init__(self, model, table, to_model: np.ndarray, resolver, weight: float,
                 test: Optional[Sequence[np.ndarray]] = None):
        self.model, self.table, self.resolver, self.weight = model, table, resolver, weight
        self.to_model = np.asarray(to_model, dtype=np.int64)
        self.model_songs = int(model.num_items_)
        self.size = len(self.to_model)
        self.test = list(test) if test is not None else []
        self.top = TOP
        self.fit_seconds = 0.0  # nothing is fitted: the Markov table is loaded

    @classmethod
    def from_files(cls, model_path: Path, markov_dir: Path, hybrid_dir: Path, names_dir: Path, open_dir: Path,
                   weight_report: Path, device: str = "cpu") -> "OpenRecommender":
        from .markov_table import MarkovTable
        from .resolve import OpenResolver
        from .sasrec import load_model
        from .sessions import load_sessions

        weight = json.loads(Path(weight_report).read_text())["chosen_weight"]
        rec = cls(load_model(model_path, device), MarkovTable(Path(markov_dir), keep=10**9),
                  np.load(Path(hybrid_dir) / "to_model.npy"), OpenResolver(names_dir, Path(open_dir) / "vocab.parquet"),
                  weight, test=load_sessions(Path(open_dir) / "test.parquet"))
        assert len(rec.to_model) == rec.resolver.size(), "to_model.npy and the name index cover different songs"
        reports = Path(weight_report).parent
        if (reports / "open_hybrid_test.json").exists() and (reports / "open_transformer.json").exists():
            h = json.loads((reports / "open_hybrid_test.json").read_text())
            t = json.loads((reports / "open_transformer.json").read_text())["laptop"]["test"]["transformer_alone"]
            rec.scores = {"markov": h["markov_all"]["hit@20"]["mean"], "transformer": t["hit@20"]["mean"],
                          "blend": h["hybrid"]["hit@20"]["mean"]}
        rec.files = {"model": str(model_path), "markov": str(markov_dir), "weight_report": str(weight_report),
                     "names": str(names_dir), "open_sittings": str(open_dir)}
        return rec

    # ---- ranking, by open song index ------------------------------------------------------------

    def _model_history(self, history: np.ndarray) -> np.ndarray:
        mapped = self.to_model[history]
        return mapped[mapped >= 0]

    def _probs(self, history: np.ndarray):
        """The transformer's probability of each of its songs next, or None with nothing it can read."""
        import torch

        from .gru import PAD

        seq = self._model_history(np.asarray(history, dtype=np.int64)[-MAX_HISTORY:])
        if len(seq) == 0:
            return None
        items = (torch.as_tensor(seq) + 1).unsqueeze(0).to(next(self.model.model_.parameters()).device)
        with torch.no_grad():
            scores = self.model.model_(items)[0, -1]
        scores[PAD] = float("-inf")
        return torch.softmax(scores, dim=-1)[1:].cpu()

    def _followers(self, last: int):
        """(followers best first, their Markov shares), all of them."""
        f, c = self.table.followers(int(last))
        return f, c / max(int(self.table.followed_[last]), 1)

    def _parts(self, history: np.ndarray, probs):
        """Candidates and both probabilities, in open_hybrid.Candidates' order."""
        f_ids, share = self._followers(int(history[-1]))
        f_ids, share = f_ids[:FOLLOWERS], share[:FOLLOWERS]
        if probs is None:
            t_ids, t_p = np.empty(0, np.int64), np.empty(0)
        else:
            best = probs.topk(min(TOP, probs.shape[0]))
            t_ids, t_p = best.indices.numpy().astype(np.int64), best.values.numpy().astype(np.float64)
        where = {int(b): i for i, b in enumerate(f_ids)}
        m_for_t = np.array([share[where[int(b)]] if int(b) in where else 0.0 for b in t_ids])
        extra = ~np.isin(f_ids, t_ids)
        f_p = np.zeros(int(extra.sum()))
        if probs is not None:
            inside = f_ids[extra] < probs.shape[0]
            f_p[inside] = probs[f_ids[extra][inside]].numpy()
        return (np.concatenate([t_ids, f_ids[extra]]), np.concatenate([t_p, f_p]),
                np.concatenate([m_for_t, share[extra]]))

    def _pad(self, ids: np.ndarray, k: int) -> np.ndarray:
        from .baselines import _pad

        return _pad(np.asarray(ids, dtype=np.int64)[:k], self.table.top_, k)

    def ranked(self, history: Sequence[int], k: int = 20, system: str = "blend", probs="auto") -> np.ndarray:
        """Top-k open song indices for a non-empty history of open song indices."""
        history = np.asarray(history, dtype=np.int64)[-MAX_HISTORY:]
        if system == "markov":
            return self.table.recommend(history, k)
        probs = self._probs(history) if isinstance(probs, str) else probs
        if system == "transformer":
            return self.table.top_[:k] if probs is None else probs.topk(k).indices.numpy().astype(np.int64)
        ids, p_t, p_m = self._parts(history, probs)
        score = self.weight * p_m + (1.0 - self.weight) * p_t
        return self._pad(ids[np.argsort(-score, kind="stable")[:k]], k)

    # ---- the API's view ---------------------------------------------------------------------------

    def resolve(self, items: Sequence[Item]):
        items = [{"recording_id": it} if isinstance(it, str) else dict(it) for it in items]
        found = self.resolver.resolve(items)
        used, out = [], []
        described = self.describe([f["idx"] for f in found if RULE_NAMES[f["rule"]] in USED])
        for it, f in zip(items, found):
            rule = RULE_NAMES[f["rule"]]
            entry = {"given": {k: it.get(k) for k in ("recording_id", "track", "artist")}, "rule": rule,
                     "used": rule in USED, "note": OPEN_NOTES[rule], "song": None, "heard_as": None}
            if entry["used"]:
                used.append(int(f["idx"]))
                entry["song"] = described.pop(0)
            out.append(entry)
        return used, out

    def recommend(self, recording_ids: Sequence[Item], k: int = 20, system: str = "blend") -> Dict:
        if system not in SYSTEMS:
            raise ValueError(f"system must be one of {SYSTEMS}")
        k = int(k)
        if not 1 <= k <= 100:
            raise ValueError("k must be between 1 and 100")
        history, resolution = self.resolve(recording_ids)
        used = history[-MAX_HISTORY:]
        out = {"system": system, "k": k, "used": len(used),
               "dropped": [self._label(r["given"]) for r in resolution if not r["used"]],
               "ignored_as_too_old": len(history) - len(used), "fallback": None, "resolution": resolution}
        if not used:
            out["fallback"] = "popularity: no song in the history was heard in training"
            ids, probs, last = self.table.top_[:k], None, None
        else:
            probs = self._probs(np.asarray(used))
            ids, last = self.ranked(used, k, system, probs), used[-1]
            never_followed = len(self.table.followers(last)[0]) == 0
            if system == "markov" and never_followed:
                out["fallback"] = "popularity: the last song was never followed in training"
            elif system == "transformer" and probs is None:
                out["fallback"] = "popularity: the transformer knows no song in the history"
            elif system == "blend" and probs is None:
                out["fallback"] = ("popularity: the transformer knows no song in the history and the last song "
                                   "was never followed in training" if never_followed
                                   else "markov: the transformer knows no song in the history")
        out["last_song"] = self.describe([last])[0] if last is not None else None
        out["results"] = self._annotate(ids, last, probs)
        return out

    def describe(self, ids: Sequence[int]) -> List[Dict]:
        return [dict(s, recommendable=True) for s in self.resolver.songs(ids)]

    def _annotate(self, ids, last: Optional[int], probs) -> List[Dict]:
        share = {}
        if last is not None:
            f, s = self._followers(last)
            share = dict(zip(f.tolist(), s.tolist()))
        out = []
        for rank_, (song, info) in enumerate(zip(np.asarray(ids).tolist(), self.describe(ids)), 1):
            p_model = None
            if probs is not None:
                p_model = float(probs[song]) if song < probs.shape[0] else 0.0
            out.append({"rank": rank_, **info, "p_markov": share.get(song, 0.0), "p_model": p_model,
                        "seen_pair": (song in share) if last is not None else None})
        return out

    def replay(self, sitting: Optional[int] = None, k: int = 20, show: int = 5, seed: Optional[int] = None) -> Dict:
        if not self.test:
            raise ValueError("no test sittings loaded")
        if sitting is None:
            rng = np.random.default_rng(seed)
            fits = [i for i, x in enumerate(self.test) if 5 <= len(x) <= 15]
            sitting = int(rng.choice(fits))
        if not 0 <= sitting < len(self.test):
            raise ValueError(f"sitting must be between 0 and {len(self.test) - 1}")
        s = self.test[sitting]
        steps = []
        for t in range(1, len(s)):
            prefix, answer = s[:t], int(s[t])
            probs = self._probs(prefix)
            f_ids = self.table.followers(int(prefix[-1]))[0]
            step = {"heard": t, "answer": self.describe([answer])[0],
                    "answer_seen_pair": bool(np.isin(answer, f_ids)),
                    "answer_is_replay": bool(np.isin(answer, prefix)), "systems": {}}
            for system in SYSTEMS:
                ids = self.ranked(prefix, k, system, probs)
                where = np.flatnonzero(ids == answer)
                step["systems"][system] = {"rank": int(where[0]) + 1 if where.size else None,
                                           "top": self._annotate(ids[:show], int(prefix[-1]), probs)}
            steps.append(step)
        hits = {sys_: sum(st["systems"][sys_]["rank"] is not None for st in steps) for sys_ in SYSTEMS}
        return {"sitting": sitting, "of": len(self.test), "k": k, "songs": self.describe(s.tolist()),
                "steps": steps, "hits": hits}

    def search(self, query: str, limit: int = 20) -> List[Dict]:
        return [{"recording_id": r["recording_id"], "track": r["track"], "artist": r["artist"],
                 "plays": r["plays"], "recommendable": True} for r in self.resolver.search(query, limit)]

    def health(self) -> Dict:
        out = {"songs": self.size, "searchable_songs": self.size, "transformer_songs": self.model_songs,
               "service": "open: Markov over every song heard in training + the transformer over songs with 5+ plays"}
        if getattr(self, "scores", None):
            out["scores"] = {k: round(v, 3) for k, v in self.scores.items()}
            out["scores_note"] = ("Measured on 20,000 test sittings (4 to 6 December 2026) in which the next song can be "
                                  "any song heard in training, with the predictions fixed before the run.")
        return out
