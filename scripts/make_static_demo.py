"""Precompute the open demo's answers, for a static copy of the demo page that needs no server.

The page is the same demo.html; site/static_api.js answers its requests from the files written here:
  - starting songs: the most played ones (at most PER_ARTIST per artist) and some rarer ones from beyond the 100,000;
  - for each, the three systems' top 10 after that song, and after that song followed by any
    song a system recommended (two-song sittings);
  - full replays of test sittings, picked at random as the live demo picks them.
Answers come from the same OpenRecommender methods the API calls, and a sample is checked against
OpenRecommender.recommend itself.

    .venv/bin/python scripts/make_static_demo.py            # writes dist/static
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from upnext.serve import SYSTEMS
from upnext.serve_open import OpenRecommender

K = 10
PER_ARTIST = 10  # so a few artists do not fill the list
P = Path("data/processed")


def answers(rec: OpenRecommender, history: list) -> dict:
    """What /recommend returns for each system, as (song, p_markov, p_model, seen_pair) rows plus the fallback."""
    if history:
        probs = rec._probs(np.asarray(history))
        last = history[-1]
    else:
        probs, last = None, None
    out = {}
    for system in SYSTEMS:
        ids = rec.ranked(history, K, system, probs) if history else rec._popular(K)
        rows = rec._annotate(ids, last, probs)
        out[system] = {"fallback": rec._fallback(system, last, probs),
                       "results": [[r["recording_id"], r["p_markov"], r["p_model"], r["seen_pair"]] for r in rows]}
        for r in rows:
            SONGS[r["recording_id"]] = [r["track"], r["artist"], r["plays"]]
    for s in rec.describe(history):  # the page names the sitting's own songs too
        SONGS[s["recording_id"]] = [s["track"], s["artist"], s["plays"]]
    return out


SONGS: dict = {}


def starting_songs(rec: OpenRecommender, popular: int, rare: int, seed: int) -> list:
    """Open indices: the most played songs with at most PER_ARTIST per artist, then rarer songs that some song followed."""
    rng = np.random.default_rng(seed)
    names = pd.read_parquet(P / "names/recordings.parquet", columns=["item", "artist"])
    vocab = pd.read_parquet(P / "sessions_open/vocab.parquet", columns=["idx", "item"])
    v = vocab.merge(names, on="item").sort_values("idx")
    top = v[v["idx"] < 100_000]
    shown_first = [int(i) for i in rec._popular(K)]  # the page opens on these, and each can be clicked
    rest = top[top.groupby("artist").cumcount() < PER_ARTIST]["idx"]
    shown = set(shown_first)
    picked = shown_first + [int(i) for i in rest if i not in shown][:popular - len(shown_first)]
    for lo, hi, n in ((100_000, rec.model_songs, rare // 2), (rec.model_songs, rec.size, rare - rare // 2)):
        pool = rng.permutation(np.arange(lo, hi))
        took = 0
        for i in pool:
            if took == n:
                break
            if len(rec.table.followers(int(i))[0]) >= 5:  # rare, but Markov has something to say
                picked.append(int(i))
                took += 1
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--popular", type=int, default=9_500)
    ap.add_argument("--rare", type=int, default=500)
    ap.add_argument("--replays", type=int, default=150)
    ap.add_argument("--check", type=int, default=30, help="histories compared against recommend() itself")
    ap.add_argument("--out", type=Path, default=Path("dist/static"))
    args = ap.parse_args()

    t0 = time.time()
    rec = OpenRecommender.from_files(P / "models/sasrec_425k.pt", P / "markov_open", P / "hybrid", P / "names",
                                     P / "sessions_open", Path("reports/open_hybrid_val.json"))
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "data/start").mkdir(parents=True)
    (args.out / "data/replay").mkdir(parents=True)

    starts = starting_songs(rec, args.popular, args.rare, seed=0)
    rid = {i: s["recording_id"] for i, s in zip(starts, rec.describe(starts))}
    by_rid = {}
    checked = 0
    for n, a in enumerate(starts, 1):
        SONGS.clear()
        tree = {"": answers(rec, [a])}
        nexts = dict.fromkeys(r[0] for sys_ in tree[""].values() for r in sys_["results"])
        used = rec.resolve(list(nexts))[0]
        assert len(used) == len(nexts)  # every recommended song was heard in training
        idx_of = dict(zip(nexts, used))
        for b_rid, b in idx_of.items():
            tree[b_rid] = answers(rec, [a, b])
            if checked < args.check:  # the precomputed answer must be exactly what the API gives
                for system in SYSTEMS:
                    live = rec.recommend([rid[a], b_rid], K, system)
                    assert [r["recording_id"] for r in live["results"]] == [r[0] for r in tree[b_rid][system]["results"]]
                    assert live["fallback"] == tree[b_rid][system]["fallback"]
                checked += 1
        (args.out / f"data/start/{rid[a]}.json").write_text(json.dumps({"songs": SONGS, "after": tree},
                                                                        separators=(",", ":")))
        by_rid[rid[a]] = n
        if n % 500 == 0:
            print(f"{n}/{len(starts)} starting songs, {time.time() - t0:.0f} s", flush=True)

    SONGS.clear()
    popular = answers(rec, [])
    start_rows = [[s["recording_id"], s["track"], s["artist"], s["plays"]] for s in rec.describe(starts)]

    rng = np.random.default_rng(0)
    replays = sorted(int(i) for i in rng.choice(rec.replayable, size=args.replays, replace=False))
    for i in replays:
        (args.out / f"data/replay/{i}.json").write_text(json.dumps(rec.replay(sitting=i), separators=(",", ":")))

    health = rec.health()
    health.update(status="ok", systems=list(SYSTEMS), blend_weight=rec.weight)
    # The search list is its own file, loaded only when someone searches, so the page opens fast.
    (args.out / "data/starts.json").write_text(json.dumps(start_rows, separators=(",", ":")))
    meta = {"health": health, "start_count": len(start_rows), "popular": {"songs": SONGS, "after": {"": popular}},
            "replays": replays, "of": len(rec.test), "checked": checked}
    (args.out / "data/meta.json").write_text(json.dumps(meta, separators=(",", ":")))

    page = Path("src/upnext/static/demo.html").read_text()
    assert page.count("<script>") == 1
    (args.out / "index.html").write_text(page.replace("<script>", '<script src="static_api.js"></script>\n<script>'))
    shutil.copy("site/static_api.js", args.out / "static_api.js")
    shutil.copy("site/README.md", args.out / "README.md")
    print(f"{len(starts)} starting songs, {len(replays)} replays, {checked} histories checked against recommend(); "
          f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
