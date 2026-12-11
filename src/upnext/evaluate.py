"""Next-item evaluation with bootstrap confidence intervals.

For every test session [a, b, c, d] the model is asked three questions:
given [a] predict b, given [a, b] predict c, given [a, b, c] predict d.

Metrics at cutoff K:
  hit@K : share of questions where the true next song is in the top K
  mrr@K : mean of 1/rank of the true song (0 if it is outside the top K)

Each session gets one score (the mean over its questions), and the
confidence interval resamples SESSIONS, not questions, because questions
inside one session are not independent.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np


def sample_sessions(sessions: Sequence[np.ndarray], max_sessions: Optional[int] = None, seed: int = 0):
    """The random sample of sittings that gets scored. Same seed, same sample, for every model."""
    if max_sessions is not None and len(sessions) > max_sessions:
        pick = np.random.default_rng(seed).choice(len(sessions), max_sessions, replace=False)
        sessions = [sessions[i] for i in pick]
    return sessions


def fresh_sessions(sessions: Sequence[np.ndarray], used: int = 20_000, seed: int = 0):
    """The sittings that sample_sessions(sessions, used, seed) did not pick, in file order.

    Every reported test number comes from that sample, so these sittings have never
    been scored. docs/fresh_test_plan.md scores them once, as a check on the sample.
    """
    if len(sessions) <= used:
        return []
    picked = np.zeros(len(sessions), dtype=bool)
    picked[np.random.default_rng(seed).choice(len(sessions), used, replace=False)] = True
    return [s for s, p in zip(sessions, picked) if not p]


def session_scores(model, sessions: Sequence[np.ndarray], k: int = 20, max_sessions: Optional[int] = None,
                   seed: int = 0) -> Dict[str, np.ndarray]:
    """Per-session hit@k and mrr@k. `model.recommend(prefix, k)` returns item ids, best first."""
    sessions = sample_sessions(sessions, max_sessions, seed)
    hits = np.zeros(len(sessions))
    mrrs = np.zeros(len(sessions))
    # Models that can answer every prefix of a sitting in one pass (the neural
    # ones) offer recommend_all; it must give the same answers as recommend.
    batched = getattr(model, "recommend_all", None)
    for i, sess in enumerate(sessions):
        h = r = 0.0
        all_recs = batched(sess, k) if batched is not None else None
        for t in range(1, len(sess)):
            recs = np.asarray(all_recs[t - 1] if all_recs is not None else model.recommend(sess[:t], k))
            where = np.flatnonzero(recs == sess[t])
            if where.size:
                h += 1.0
                r += 1.0 / (where[0] + 1)
        n = len(sess) - 1
        hits[i], mrrs[i] = h / n, r / n
    return {f"hit@{k}": hits, f"mrr@{k}": mrrs}


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Mean with a percentile bootstrap interval."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = values[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(values.mean()), "lo": float(lo), "hi": float(hi), "n": int(n)}


def paired_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """CI for mean(a - b) on the SAME sessions. If the interval excludes 0, the gap is real."""
    return bootstrap_ci(a - b, n_boot, alpha, seed)


def evaluate(model, sessions: Sequence[np.ndarray], k: int = 20, max_sessions: Optional[int] = None) -> Dict[str, Dict[str, float]]:
    scores = session_scores(model, sessions, k, max_sessions)
    return {name: bootstrap_ci(vals) for name, vals in scores.items()}
