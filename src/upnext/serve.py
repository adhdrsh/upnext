"""The recommender behind the API and demo: the study's frozen models, answering one history at a time.

Three systems, each ranked exactly as the evaluation code ranked it:
  markov       MarkovNext (the baseline in every results table), padded with popularity
  transformer  the saved model's top songs, as run_fresh scores it (the top of the blend's candidates)
  blend        weight * P_markov + (1 - weight) * P_model over the blend's candidates (blend.Blend)

check_serve.py confirms on test prefixes that the lists are identical to the evaluation code's.
Nothing here is tuned: the weight comes from the saved blend report.

A history item is a recording id, or track and artist text (or both). With the name index loaded
(resolve.py), each is resolved by the rules all-songs plan step 3 chose on test:
  known        a recording id among the 100,000 known songs: used
  same name    otherwise, its name matches a known song: that song is used
  artist only  otherwise, the artist has known songs: skipped, because standing one of them in
               made every system worse (reports/standin_test.json)
  unknown      otherwise: skipped
The response lists the resolution of every item. Without the index, only known recording ids are used.

Every result also carries what the demo needs to show where each system wins: the Markov and
model probabilities and whether the song ever followed the last one in training (the "pair seen
in training" slice).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from .baselines import MarkovNext
from .blend import MarkovProbs, last_parts, rank
from .sessions import load_sessions

SYSTEMS = ("blend", "markov", "transformer")
MAX_HISTORY = 50  # the longest sitting the models were trained and scored on
USED = ("known", "same name")
RULE_NAMES = {"known": "known", "same name": "same name", "artist": "artist only", "unknown": "unknown"}
NOTES = {
    "known": None,
    "same name": "not among the known recordings, but its name matches a known song, which is used",
    "artist only": "the artist has known songs, but standing one in made recommendations worse, so it is skipped",
    "unknown": "not a known song or artist, so it is skipped",
}
Item = Union[str, Dict[str, Optional[str]]]


class Recommender:
    def __init__(self, model, train: Sequence[np.ndarray], catalogue, weight: float, top: int = 100,
                 test: Optional[Sequence[np.ndarray]] = None, resolver=None):
        t = time.time()
        self.resolver = resolver  # resolve.Resolver over every song heard in training, or None
        self._set_test(test)
        self.model, self.weight, self.top = model, weight, top
        self.markov = MarkovNext().fit(train)          # ranking, as in the results tables
        self.markov_probs = MarkovProbs().fit(train)     # the blend's Markov term, as in run_blend and run_fresh
        self.followers = MarkovProbs(keep=10**9).fit(train)  # every follower: probabilities and the seen-pair flag
        self.fit_seconds = time.time() - t
        self.catalogue = catalogue.sort_values("idx").reset_index(drop=True)
        assert (self.catalogue["idx"].to_numpy() == np.arange(len(self.catalogue))).all()
        self.index = {item: i for i, item in enumerate(self.catalogue["item"])}

    @classmethod
    def from_files(cls, sessions_dir: Path, model_path: Path, blend_report: Path, catalogue_path: Path,
                   device: str = "cpu", names_dir: Optional[Path] = None) -> "Recommender":
        import pandas as pd

        from .resolve import Resolver
        from .sasrec import load_model

        setup = json.loads(Path(blend_report).read_text())["_setup"]
        assert setup["model"] == Path(model_path).name, f"{blend_report} was tuned for {setup['model']}"
        rec = cls(load_model(model_path, device), load_sessions(Path(sessions_dir) / "train.parquet"),
                  pd.read_parquet(catalogue_path), setup["weight"],
                  test=load_sessions(Path(sessions_dir) / "test.parquet"),
                  resolver=Resolver(names_dir) if names_dir is not None else None)
        rec.files = {"model": str(model_path), "blend_report": str(blend_report), "catalogue": str(catalogue_path),
                     "names": str(names_dir) if names_dir is not None else None}
        return rec

    def _set_test(self, test) -> None:
        self.test = list(test) if test is not None else []  # for the demo's replay; never used to choose anything
        self.replayable = [i for i, x in enumerate(self.test) if 5 <= len(x) <= 15]  # picked from at random

    # ---- ranking, by song index ---------------------------------------------------------------

    def _probs(self, history: np.ndarray):
        """The model's probability of every song next, given the history (one forward pass)."""
        return self.model.probabilities_all(np.append(history, 0))[-1]

    def _parts(self, history: np.ndarray, probs):
        """Candidate songs and both probabilities for the last position, as Blend.parts builds them."""
        return last_parts(probs, self.markov_probs, history[-1], self.top)

    def ranked(self, history: Sequence[int], k: int = 20, system: str = "blend", probs=None) -> np.ndarray:
        """Top-k song indices for a non-empty history of song indices."""
        history = np.asarray(history, dtype=np.int64)[-MAX_HISTORY:]
        if system == "markov":
            return self.markov.recommend(history, k)
        probs = self._probs(history) if probs is None else probs
        parts = self._parts(history, probs)
        return parts[0][:k] if system == "transformer" else rank(parts, self.weight, k)

    # ---- the API's view: recording ids in, named songs out --------------------------------------

    def resolve(self, items: Sequence[Item]):
        """(song indices used, in order; one resolution per item, in order)."""
        items = [{"recording_id": it} if isinstance(it, str) else dict(it) for it in items]
        if self.resolver is not None:
            found = self.resolver.resolve(items)
        else:
            found = [{"rule": "known", "idx": self.index[it["recording_id"]]} if it.get("recording_id") in self.index
                     else {"rule": "unknown", "idx": None} for it in items]
        used, out = [], []
        described = iter(self.describe([f["idx"] for f in found if RULE_NAMES[f["rule"]] in USED]))
        for it, f in zip(items, found):
            rule = RULE_NAMES[f["rule"]]
            entry = {"given": {k: it.get(k) for k in ("recording_id", "track", "artist")}, "rule": rule,
                     "used": rule in USED, "note": NOTES[rule], "song": None, "heard_as": None}
            if entry["used"]:
                used.append(int(f["idx"]))
                entry["song"] = next(described)
            if rule != "known" and f.get("track") is not None:  # the usual spelling of an unknown id
                entry["heard_as"] = {"track": f.get("track"), "artist": f.get("artist")}
            out.append(entry)
        return used, out

    @staticmethod
    def _label(given: Dict) -> str:
        if given.get("recording_id"):
            return given["recording_id"]
        return " - ".join(x for x in (given.get("track"), given.get("artist")) if x)

    def recommend(self, recording_ids: Sequence[Item], k: int = 20, system: str = "blend") -> Dict:
        if system not in SYSTEMS:
            raise ValueError(f"system must be one of {SYSTEMS}")
        k = int(k)
        if not 1 <= k <= 100:
            raise ValueError("k must be between 1 and 100")
        history, resolution = self.resolve(recording_ids)
        used = history[-MAX_HISTORY:]
        dropped = [self._label(r["given"]) for r in resolution if not r["used"]]
        out = {"system": system, "k": k, "used": len(used), "dropped": dropped,
               "ignored_as_too_old": len(history) - len(used), "fallback": None, "resolution": resolution}
        if not used:
            ids, probs, last = self._popular(k), None, None
        else:
            probs = self._probs(np.asarray(used))
            ids, last = self.ranked(used, k, system, probs), used[-1]
        out["fallback"] = self._fallback(system, last, probs)
        out["last_song"] = self.describe([last])[0] if last is not None else None
        out["results"] = self._annotate(ids, last, probs)
        return out

    # Where the two services differ: what popularity is, who follows a song, and why a list fell back.
    def _popular(self, k: int) -> np.ndarray:
        return self.markov.pop_.top_[:k]

    def _follower_ids(self, last: int) -> np.ndarray:
        return self.followers.lookup(last)[0]

    def _fallback(self, system: str, last: Optional[int], probs) -> Optional[str]:
        if last is None:
            return "popularity: no known song in the history"
        if system == "markov" and self.markov_probs.lookup(last)[0].size == 0:
            return "popularity: the last song was never followed in training"
        return None

    def describe(self, ids: Sequence[int]) -> List[Dict]:
        rows = self.catalogue.iloc[list(ids)]
        def text(v):  # a missing name reads back from Parquet as NaN
            return v if isinstance(v, str) else None

        return [{"recording_id": r.item, "track": text(r.track), "artist": text(r.artist), "plays": int(r.plays),
                 "recommendable": True} for r in rows.itertuples()]

    def _annotate(self, ids, last: Optional[int], probs) -> List[Dict]:
        f_ids, f_p = self.followers.lookup(last) if last is not None else (np.empty(0, np.int64), np.empty(0))
        out = []
        for rank_, (song, info) in enumerate(zip(ids, self.describe(ids)), 1):
            j = np.searchsorted(f_ids, song)
            seen = bool(j < len(f_ids) and f_ids[j] == song)
            out.append({"rank": rank_, **info,
                        "p_markov": float(f_p[j]) if seen else 0.0,
                        "p_model": float(probs[song]) if probs is not None else None,
                        "seen_pair": seen if last is not None else None})
        return out

    def replay(self, sitting: Optional[int] = None, k: int = 20, show: int = 5, seed: Optional[int] = None) -> Dict:
        """Step through a test sitting: at each song, where did each system rank the song that came next?

        A rank of None means the answer was not in that system's top k (a miss, as in the evaluation).
        With no sitting given, one with 5 to 15 songs is picked at random.
        """
        if not self.test:
            raise ValueError("no test sittings loaded")
        if sitting is None:
            rng = np.random.default_rng(seed)
            sitting = int(rng.choice(self.replayable))
        if not 0 <= sitting < len(self.test):
            raise ValueError(f"sitting must be between 0 and {len(self.test) - 1}")
        s = self.test[sitting]
        steps = []
        for t in range(1, len(s)):
            prefix, answer = s[:t], int(s[t])
            probs = self._probs(prefix[-MAX_HISTORY:])
            f_ids = self._follower_ids(int(prefix[-1]))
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
        """Songs whose track or artist contains the query (case ignored), most played first. With the
        name index loaded, every song heard in training, each marked whether it can be recommended."""
        if self.resolver is not None:
            return [{"recording_id": r["recording_id"], "track": r["track"], "artist": r["artist"],
                     "plays": r["plays"], "recommendable": r["idx"] is not None}
                    for r in self.resolver.search(query, limit)]
        q = query.strip().lower()
        if not q:
            return []
        c = self.catalogue
        hit = (c["track"].str.lower().str.contains(q, regex=False, na=False)
               | c["artist"].str.lower().str.contains(q, regex=False, na=False))
        return self.describe(c.index[hit][:limit])  # the catalogue is in popularity order
