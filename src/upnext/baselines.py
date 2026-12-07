"""Non-neural baselines. Any neural model has to beat these to earn its place.

Every model has the same two methods:
    fit(sessions)            sessions = list of int arrays of item indices
    recommend(prefix, k)     -> up to k item indices, best first
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Sequence

import numpy as np


class Popularity:
    """Always recommend the most-played songs. The floor every model must clear."""

    def fit(self, sessions: Sequence[np.ndarray]) -> "Popularity":
        counts = Counter()
        for s in sessions:
            counts.update(s.tolist())
        self.top_ = np.array([item for item, _ in counts.most_common()], dtype=np.int64)
        return self

    def recommend(self, prefix: np.ndarray, k: int) -> np.ndarray:
        return self.top_[:k]


class MarkovNext:
    """Recommend what most often came directly after the last song. Falls back to popularity."""

    def __init__(self, keep: int = 200):
        self.keep = keep

    def fit(self, sessions: Sequence[np.ndarray]) -> "MarkovNext":
        nxt: Dict[int, Counter] = defaultdict(Counter)
        for s in sessions:
            for a, b in zip(s[:-1].tolist(), s[1:].tolist()):
                nxt[a][b] += 1
        self.next_ = {a: np.array([b for b, _ in c.most_common(self.keep)], dtype=np.int64) for a, c in nxt.items()}
        self.pop_ = Popularity().fit(sessions)
        return self

    def recommend(self, prefix: np.ndarray, k: int) -> np.ndarray:
        recs = self.next_.get(int(prefix[-1]), np.empty(0, dtype=np.int64))[:k]
        return _pad(recs, self.pop_.top_, k)


class SessionCooc:
    """Score songs by how often they shared a session with songs in the prefix.

    Recent songs in the prefix count more (weight decays going back in time).
    Order inside a session is otherwise ignored, which is exactly what a
    sequence model claims to improve on.
    """

    def __init__(self, keep: int = 200, decay: float = 0.8, window: int = 10):
        self.keep, self.decay, self.window = keep, decay, window

    def fit(self, sessions: Sequence[np.ndarray]) -> "SessionCooc":
        co: Dict[int, Counter] = defaultdict(Counter)
        for s in sessions:
            uniq = list(dict.fromkeys(s.tolist()))
            for a in uniq:
                for b in uniq:
                    if a != b:
                        co[a][b] += 1
        self.neigh_ = {a: c.most_common(self.keep) for a, c in co.items()}
        self.pop_ = Popularity().fit(sessions)
        return self

    def recommend(self, prefix: np.ndarray, k: int) -> np.ndarray:
        scores: Counter = Counter()
        weight = 1.0
        for item in prefix[::-1][: self.window].tolist():
            for other, count in self.neigh_.get(item, ()):
                scores[other] += weight * count
            weight *= self.decay
        recs = np.array([i for i, _ in scores.most_common(k)], dtype=np.int64)
        return _pad(recs, self.pop_.top_, k)


def _pad(recs: np.ndarray, fallback: np.ndarray, k: int) -> np.ndarray:
    """Fill up to k with fallback items not already recommended."""
    if len(recs) >= k:
        return recs[:k]
    seen = set(recs.tolist())
    extra: List[int] = []
    for item in fallback.tolist():
        if item not in seen:
            extra.append(item)
            if len(recs) + len(extra) >= k:
                break
    return np.concatenate([recs, np.array(extra, dtype=np.int64)])


BASELINES = {"popularity": Popularity, "markov": MarkovNext, "cooc": SessionCooc}
