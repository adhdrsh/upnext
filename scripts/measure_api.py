"""Plan step 5: how fast and how big is the service on this laptop?

Starts the API as its own process (two torch threads, as for every other run), then measures from
outside, as a client would:
  - start-up: from launch to the first successful /health
  - memory: the server process's resident size after start-up and after all requests
  - latency of POST /recommend for each system, over the same 1,000 test prefixes as check_serve.py,
    one request at a time, timed at the client (so it includes HTTP and JSON)
  - latency of GET /replay for 50 random sittings of 5 to 15 songs

Writes reports/api_timing.json. With --service open (all-songs plan step 10), the open service
over the 1,000 open test questions of check_serve_open.py, written to reports/api_timing_open.json.

    .venv/bin/python scripts/measure_api.py
    .venv/bin/python scripts/measure_api.py --service open
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from upnext.sessions import load_sessions

ROOT = Path(__file__).resolve().parents[1]
PORT, K, N, REPLAYS, SEARCHES = 8123, 20, 1000, 50, 200
URL = f"http://127.0.0.1:{PORT}"


def get(path):
    with urllib.request.urlopen(URL + path, timeout=60) as r:
        return json.loads(r.read())


def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def rss_mb(pid: int) -> float:
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)]).strip()) / 1024


def summary(seconds):
    ms = np.asarray(seconds) * 1000
    return {"n": len(ms), "median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
            "max_ms": round(float(ms.max()), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--service", choices=("known", "open"), default="known")
    service = ap.parse_args().service
    rng = np.random.default_rng(1)  # the same prefixes as check_serve.py / check_serve_open.py
    prefixes = []
    if service == "known":
        sessions = ROOT / "data/processed/sessions"
        test = load_sessions(sessions / "test.parquet")
        cat = pd.read_parquet(ROOT / "data/processed/catalogue.parquet").sort_values("idx")
    else:
        from upnext.evaluate import sample_sessions

        sessions = ROOT / "data/processed/sessions_open"
        test = sample_sessions(load_sessions(sessions / "test.parquet"), 20_000)
        cat = pd.read_parquet(ROOT / "data/processed/names/recordings.parquet", columns=["item", "track", "artist"])
    items = pd.read_parquet(sessions / "vocab.parquet").sort_values("idx")["item"].to_numpy()
    for i in rng.choice(len(test), N, replace=False):
        s = test[i]
        prefixes.append(items[s[: int(rng.integers(1, len(s)))]].tolist())
    # the same histories given as track and artist text instead of ids
    wanted = {x for p in prefixes for x in p}
    rows = cat[cat["item"].isin(wanted)]
    by_id = {r.item: {"track": r.track, "artist": r.artist} for r in rows.itertuples()}
    as_text = [[by_id[x] for x in p] for p in prefixes]
    # searches: the first word of random artists' names, as someone might start typing
    queries = [str(a).split()[0][:12] for a in cat["artist"].dropna().sample(SEARCHES, random_state=1)
               if str(a).split()]
    del cat, rows

    started = time.time()
    server = subprocess.Popen([sys.executable, "-m", "upnext.api", "--service", service, "--port", str(PORT),
                               "--threads", "2"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while True:
            try:
                health = get("/health")
                break
            except OSError:
                if server.poll() is not None:
                    raise SystemExit("the server exited during start-up")
                time.sleep(0.2)
        startup = time.time() - started
        rss_loaded = rss_mb(server.pid)
        print(f"up in {startup:.1f} s ({health['start_seconds']} s loading), {rss_loaded:.0f} MB", flush=True)

        for p in prefixes[:20]:  # warm-up, not timed
            post("/recommend", {"history": p, "k": K, "system": "blend"})
        latency = {}
        for system in ("markov", "transformer", "blend"):
            times = []
            for p in prefixes:
                t = time.perf_counter()
                out = post("/recommend", {"history": p, "k": K, "system": system})
                times.append(time.perf_counter() - t)
                assert len(out["results"]) == K and not out["dropped"]
            latency[system] = summary(times)
            print(f"  {system}: {latency[system]}", flush=True)
        times, used = [], 0
        for p in as_text:
            t = time.perf_counter()
            out = post("/recommend", {"history": p, "k": K, "system": "blend"})
            times.append(time.perf_counter() - t)
            used += out["used"] == len(p)
        latency["blend_with_text_items"] = {**summary(times), "histories_fully_resolved": used}
        print(f"  blend, text items: {latency['blend_with_text_items']}", flush=True)
        times = []
        for q in queries:
            t = time.perf_counter()
            get("/songs?" + urllib.parse.urlencode({"q": q, "limit": 12}))
            times.append(time.perf_counter() - t)
        latency["songs_search"] = summary(times)
        print(f"  search: {latency['songs_search']}", flush=True)
        times, steps = [], 0
        for seed in range(REPLAYS):
            t = time.perf_counter()
            steps += len(get(f"/replay?seed={seed}")["steps"])
            times.append(time.perf_counter() - t)
        latency["replay"] = {**summary(times), "steps": steps}
        print(f"  replay: {latency['replay']}", flush=True)
        rss_after = rss_mb(server.pid)
    finally:
        server.terminate()
        server.wait(timeout=30)

    report = {"machine": "the project laptop, CPU, 2 torch threads", "service": service, "prefixes": N, "k": K,
              "startup_seconds": round(startup, 1), "loading_seconds_reported_by_server": health["start_seconds"],
              "memory_mb_after_startup": round(rss_loaded), "memory_mb_after_requests": round(rss_after),
              "searchable_songs": health.get("searchable_songs"), "songs": health.get("songs"), "latency": latency,
              "note": "client-side timing, one request at a time, over HTTP on 127.0.0.1; prefixes as in "
                      + ("check_serve.py" if service == "known" else "check_serve_open.py")}
    name = "api_timing.json" if service == "known" else "api_timing_open.json"
    (ROOT / "reports" / name).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
