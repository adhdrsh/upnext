"""Score the frozen systems once on the test sittings no report has used.

Implements docs/fresh_test_plan.md. Every test number in the README comes from one
random sample of 20,000 test sittings (sample_sessions, seed 0). This scores the
remaining sittings with the saved models and the blend weights from the existing
reports, and checks the plan's predictions P1 to P7 against them.

Usage:
    python -m upnext.run_fresh data/processed/sessions --dry-run 500     # timings only, no scores
    python -m upnext.run_fresh data/processed/sessions --threads 2       # the one real run
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import MarkovNext, Popularity
from .blend import Blend, MarkovProbs, rank
from .evaluate import bootstrap_ci, fresh_sessions, paired_diff_ci
from .sasrec import load_model
from .sessions import load_sessions

K = 20
HIT, MRR = f"hit@{K}", f"mrr@{K}"

# (system, model file, report that fixes its blend weight). Weights are read from the reports, never retuned.
BLENDED = [
    ("gru", "gru_large.pt", "blend.json"),
    ("sasrec_128_s0", "sasrec_128.pt", "blend_sasrec.json"),
    ("sasrec_128_s1", "sasrec_128_s1.pt", "blend_sasrec_s1.json"),
    ("sasrec_128_s2", "sasrec_128_s2.pt", "blend_sasrec_s2.json"),
]
ALONE = [("sasrec_256", "sasrec_256.pt")]

# Each system's score on the used 20,000, for the plan's size check: (report, key in it).
USED = {
    "popularity": ("baselines.json", "popularity"), "markov": ("baselines.json", "markov"),
    "gru": ("blend.json", "gru"), "blend_gru": ("blend.json", "blend"),
    **{f"sasrec_128_s{s}": (r, "sasrec") for s, r in ((0, "blend_sasrec.json"), (1, "blend_sasrec_s1.json"), (2, "blend_sasrec_s2.json"))},
    **{f"blend_sasrec_128_s{s}": (r, "blend") for s, r in ((0, "blend_sasrec.json"), (1, "blend_sasrec_s1.json"), (2, "blend_sasrec_s2.json"))},
    "sasrec_256": ("sasrec_256.json", "sasrec"),
}

SEEDS = (0, 1, 2)
# (id, what is predicted, a, b, metric, sign): passes if the paired interval of a - b lies entirely on `sign`'s side of zero.
PREDICTIONS = (
    [("P1", f"transformer seed {s} beats Markov on hit rate", f"sasrec_128_s{s}", "markov", HIT, +1) for s in SEEDS]
    + [("P2", f"transformer seed {s} is behind Markov on MRR", f"sasrec_128_s{s}", "markov", MRR, -1) for s in SEEDS]
    + [("P3", "tuned GRU is behind Markov on hit rate", "gru", "markov", HIT, -1),
       ("P4", "Markov + GRU blend beats Markov on hit rate", "blend_gru", "markov", HIT, +1),
       ("P4", "Markov + GRU blend beats Markov on MRR", "blend_gru", "markov", MRR, +1)]
    + [("P5", f"transformer blend seed {s} beats Markov on hit rate", f"blend_sasrec_128_s{s}", "markov", HIT, +1) for s in SEEDS]
    + [("P6", f"transformer blend seed {s} beats the GRU blend on hit rate", f"blend_sasrec_128_s{s}", "blend_gru", HIT, +1) for s in SEEDS]
    + [("P7", f"width 256 is below width 128 seed {s} on hit rate", "sasrec_256", f"sasrec_128_s{s}", HIT, -1) for s in SEEDS]
)
# Reported without a prediction: the plan says its sign already varied across seeds.
UNPREDICTED = [(f"transformer blend seed {s} minus Markov on MRR", f"blend_sasrec_128_s{s}", "markov", MRR) for s in SEEDS]


def _score(recs, target):
    where = np.flatnonzero(np.asarray(recs) == target)
    return (1.0, 1.0 / (where[0] + 1)) if where.size else (0.0, 0.0)


def _score_fixed(model, sittings, every):
    """Per-sitting hit and MRR for a model that answers one prefix at a time."""
    hit, mrr = np.zeros(len(sittings)), np.zeros(len(sittings))
    for i, s in enumerate(sittings):
        n = len(s) - 1
        for t in range(1, len(s)):
            h, r = _score(model.recommend(s[:t], K), s[t])
            hit[i] += h / n
            mrr[i] += r / n
        if every and (i + 1) % every == 0:
            print(f"    {i + 1:,} sittings", flush=True)
    return hit, mrr


def _score_neural(model, markov_probs, weight, sittings, every):
    """Per-sitting hit and MRR for the model alone and, if weight is given, for its blend with Markov.

    The model's own list is the top of the blend's candidates, as in run_blend, so the two
    are scored from one forward pass.
    """
    alone = (np.zeros(len(sittings)), np.zeros(len(sittings)))
    blend = (np.zeros(len(sittings)), np.zeros(len(sittings)))
    b = Blend(model, markov_probs, weight if weight is not None else 0.0)
    for i, s in enumerate(sittings):
        n = len(s) - 1
        if weight is None:
            for t, recs in enumerate(model.recommend_all(s, K)):
                h, r = _score(recs, s[t + 1])
                alone[0][i] += h / n
                alone[1][i] += r / n
        else:
            for t, parts in enumerate(b.parts(s)):
                for out, recs in ((alone, parts[0][:K]), (blend, rank(parts, weight, K))):
                    h, r = _score(recs, s[t + 1])
                    out[0][i] += h / n
                    out[1][i] += r / n
        if every and (i + 1) % every == 0:
            print(f"    {i + 1:,} sittings", flush=True)
    return alone, (blend if weight is not None else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions_dir", type=Path)
    ap.add_argument("--models-dir", type=Path, default=Path("data/processed/models"))
    ap.add_argument("--reports-dir", type=Path, default=Path("reports"))
    ap.add_argument("--used", type=int, default=20_000, help="size of the sample every report used")
    ap.add_argument("--dry-run", type=int, metavar="N", help="score N fresh sittings and print timings only; no scores, no files")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", type=Path, default=Path("reports/fresh_test.json"))
    ap.add_argument("--scores-out", type=Path, default=Path("data/processed/fresh_scores.parquet"))
    args = ap.parse_args()
    if args.threads:
        import torch

        torch.set_num_threads(args.threads)

    train = load_sessions(args.sessions_dir / "train.parquet")
    test = load_sessions(args.sessions_dir / "test.parquet")
    fresh = fresh_sessions(test, args.used)
    if args.dry_run:
        fresh = [fresh[i] for i in np.random.default_rng(1).choice(len(fresh), args.dry_run, replace=False)]
    every = 0 if args.dry_run else 10_000
    print(f"test sittings: {len(test):,}   fresh sittings scored: {len(fresh):,}   "
          f"predictions: {sum(len(s) - 1 for s in fresh):,}", flush=True)

    weights = {name: json.loads((args.reports_dir / rep).read_text())["_setup"] for name, _, rep in BLENDED}
    for (name, file, rep) in BLENDED:
        assert weights[name]["model"] == file, f"{rep} was made with {weights[name]['model']}, not {file}"

    hits, mrrs, seconds = {}, {}, {}
    started = time.time()
    for name, model in (("popularity", Popularity().fit(train)), ("markov", MarkovNext().fit(train))):
        t = time.time()
        print(f"  {name}", flush=True)
        hits[name], mrrs[name] = _score_fixed(model, fresh, every)
        seconds[name] = time.time() - t
    markov_probs = MarkovProbs().fit(train)
    for name, file, _ in BLENDED + [(n, f, None) for n, f in ALONE]:
        t = time.time()
        weight = weights[name]["weight"] if name in weights else None
        print(f"  {name}" + (f" and its blend (weight {weight})" if weight is not None else ""), flush=True)
        alone, blend = _score_neural(load_model(args.models_dir / file), markov_probs, weight, fresh, every)
        hits[name], mrrs[name] = alone
        if blend is not None:
            bname = "blend_gru" if name == "gru" else f"blend_{name}"
            hits[bname], mrrs[bname] = blend
        seconds[name] = time.time() - t

    if args.dry_run:
        full = len(fresh_sessions(test, args.used))
        for name, s in seconds.items():
            print(f"  {name:<16} {s:6.1f}s   about {s * full / len(fresh) / 60:5.1f} min for all {full:,}")
        total = (time.time() - started) * full / len(fresh) / 60
        print(f"dry run: about {total:.0f} min for the full run. No scores printed or saved.")
        return

    metric = {HIT: hits, MRR: mrrs}
    used = {}
    for name, (rep, key) in USED.items():
        used[name] = json.loads((args.reports_dir / rep).read_text())[key][HIT]
    systems = {}
    for name in hits:
        ci = {HIT: bootstrap_ci(hits[name]), MRR: bootstrap_ci(mrrs[name])}
        u = used.get(name)
        ci["used_sample_hit"] = u
        ci["fresh_hit_inside_used_interval"] = None if u is None else bool(u["lo"] <= ci[HIT]["mean"] <= u["hi"])
        systems[name] = ci
    predictions = []
    for pid, what, a, b, m, sign in PREDICTIONS:
        d = paired_diff_ci(metric[m][a], metric[m][b])
        passed = d["lo"] > 0 if sign > 0 else d["hi"] < 0
        predictions.append({"id": pid, "prediction": what, "a": a, "b": b, "metric": m, "difference": d, "passed": bool(passed)})
    unpredicted = [{"what": what, "a": a, "b": b, "metric": m, "difference": paired_diff_ci(metric[m][a], metric[m][b])}
                   for what, a, b, m in UNPREDICTED]

    results = {
        "_setup": {"plan": "docs/fresh_test_plan.md", "k": K, "used_sample": args.used, "fresh_sittings": len(fresh),
                   "predictions_scored": int(sum(len(s) - 1 for s in fresh)),
                   "blend_weights": {n: w["weight"] for n, w in weights.items()},
                   "seconds": {n: round(s) for n, s in seconds.items()}},
        "systems": systems, "predictions": predictions, "unpredicted": unpredicted,
        "all_predictions_passed": all(p["passed"] for p in predictions),
    }
    print()
    for name, ci in systems.items():
        u = ci["used_sample_hit"]
        print(f"{name:<22} hit {ci[HIT]['mean']:.4f} [{ci[HIT]['lo']:.4f}, {ci[HIT]['hi']:.4f}]   MRR {ci[MRR]['mean']:.4f}"
              + (f"   used sample {u['mean']:.4f} [{u['lo']:.4f}, {u['hi']:.4f}]"
                 f"{'' if ci['fresh_hit_inside_used_interval'] else '   OUTSIDE'}" if u else ""))
    print()
    for p in predictions:
        d = p["difference"]
        print(f"{p['id']} {'pass' if p['passed'] else 'FAIL'}  {p['prediction']:<55} {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
    for u in unpredicted:
        d = u["difference"]
        print(f"--   (no prediction) {u['what']:<52} {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    args.scores_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({**{f"{n}_hit": h for n, h in hits.items()}, **{f"{n}_mrr": m for n, m in mrrs.items()},
                  "questions": [len(s) - 1 for s in fresh]}).to_parquet(args.scores_out)
    print(f"\nsaved {args.out} and {args.scores_out}")


if __name__ == "__main__":
    main()
