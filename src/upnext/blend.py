"""Blend of the Markov table and the GRU.

Both models can say "the probability that song b comes next":
  Markov:  (times b followed the last song) / (times anything followed the last song)
  GRU:     softmax of its scores, given the whole sitting so far

The blend scores each candidate song with

    weight * P_markov + (1 - weight) * P_gru

weight = 1 is pure Markov, weight = 0 is pure GRU. The weight is chosen on
validation sittings (held out of GRU training), never on the test sittings.

If the two models are right on different questions, the blend can beat both.
If one model's hits are a subset of the other's, it cannot.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np

Parts = Tuple[np.ndarray, np.ndarray, np.ndarray]  # candidate song ids, P_gru, P_markov


class MarkovProbs:
    """Next-song probabilities from counts. Keeps the `keep` most likely followers of each song."""

    def __init__(self, keep: int = 100):
        self.keep = keep

    def fit(self, sessions: Sequence[np.ndarray]) -> "MarkovProbs":
        nxt: Dict[int, Counter] = defaultdict(Counter)
        for s in sessions:
            for a, b in zip(s[:-1].tolist(), s[1:].tolist()):
                nxt[a][b] += 1
        self.next_: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for a, counts in nxt.items():
            total = sum(counts.values())
            top = sorted(counts.most_common(self.keep))  # sorted by song id, so lookups can binary-search
            self.next_[a] = (np.array([b for b, _ in top], dtype=np.int64),
                             np.array([c / total for _, c in top], dtype=np.float32))
        return self

    def lookup(self, last_song: int) -> Tuple[np.ndarray, np.ndarray]:
        """(song ids sorted ascending, their probabilities). Empty if the song was never followed in training."""
        return self.next_.get(int(last_song), (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)))


class Blend:
    """weight * Markov + (1 - weight) * GRU, over the candidates either model considers likely."""

    def __init__(self, gru, markov: MarkovProbs, weight: float = 0.5, top: int = 100):
        self.gru, self.markov, self.weight, self.top = gru, markov, weight, top

    def parts(self, session: np.ndarray) -> Iterator[Parts]:
        """For every position: the candidate songs and both models' probabilities for them.

        Candidates are the GRU's `top` most likely songs plus every follower the
        Markov table knows. A song outside both lists has a negligible blended
        score, so leaving it out does not change the top 20.
        """
        probs = self.gru.probabilities_all(session)
        best = probs.topk(min(self.top, probs.shape[1]), dim=-1)
        g_ids_all, g_p_all = best.indices.numpy(), best.values.numpy()
        for t in range(len(session) - 1):
            yield add_followers(g_ids_all[t], g_p_all[t], probs[t], self.markov, session[t])

    def recommend_all(self, session: np.ndarray, k: int) -> List[np.ndarray]:
        return [rank(p, self.weight, k) for p in self.parts(session)]

    def recommend(self, prefix: np.ndarray, k: int) -> np.ndarray:
        # parts() ignores the final item (it is the answer), so append a placeholder
        return self.recommend_all(np.append(np.asarray(prefix), 0), k)[-1]


def add_followers(g_ids: np.ndarray, g_p: np.ndarray, probs_row, markov: MarkovProbs, last: int) -> Parts:
    """The model's top songs plus Markov's followers of `last` that it did not list, with both probabilities.

    The one place the blend's candidates are built: the evaluation (Blend.parts), the service
    (serve.Recommender) and the stand-in study all call it, so they rank alike.
    """
    m_ids, m_p = markov.lookup(last)
    if m_ids.size == 0:
        return g_ids, g_p, np.zeros(len(g_ids), dtype=np.float32)
    # Markov probability of each model candidate (0 where Markov has not seen the pair)
    pos = np.minimum(np.searchsorted(m_ids, g_ids), len(m_ids) - 1)
    m_for_g = np.where(m_ids[pos] == g_ids, m_p[pos], 0.0).astype(np.float32)
    # Markov followers the model did not list: fetch the model's probability for them
    extra = ~np.isin(m_ids, g_ids)
    return (np.concatenate([g_ids, m_ids[extra]]),
            np.concatenate([g_p, probs_row[m_ids[extra]].numpy()]),
            np.concatenate([m_for_g, m_p[extra]]))


def last_parts(probs_row, markov: MarkovProbs, last: int, top: int = 100) -> Parts:
    """add_followers for one position, from that position's probability of every song."""
    best = probs_row.topk(min(top, probs_row.shape[0]))
    return add_followers(best.indices.numpy(), best.values.numpy(), probs_row, markov, last)


def rank(parts: Parts, weight: float, k: int) -> np.ndarray:
    """Top-k candidate ids by blended score, best first."""
    ids, p_gru, p_markov = parts
    score = weight * p_markov + (1.0 - weight) * p_gru
    return ids[np.argsort(-score, kind="stable")[:k]]


def tune_weight(blend: Blend, sessions: Sequence[np.ndarray], k: int = 20,
                grid: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)) -> Dict[float, float]:
    """Per-sitting hit@k on `sessions` for each weight in the grid. The model outputs are computed once."""
    cached = [(list(blend.parts(s)), s[1:]) for s in sessions]
    out = {}
    for w in grid:
        per_sitting = [np.mean([target in rank(p, w, k) for p, target in zip(parts, targets)])
                       for parts, targets in cached]
        out[float(w)] = float(np.mean(per_sitting))
    return out
