# Plan: an API and a demo for the finished models

Status: **done** (11 December 2026). All six steps are complete; the results are in the README section "API and demo".

## Why

Every result so far is offline: scores on recorded sittings. The API and demo show the study's best system answering a real question, "given these songs, what next?", and make one study finding visible: Markov and the transformer win in different places. They are a showcase for the write-up and the viva, not a product.

## What it is and is not

- **Is:** a small local HTTP service around the frozen models, a one-page demo in the browser, and two measurements (does the service give the same answers as the evaluation code, and how fast is it on the laptop).
- **Is not:** a public deployment, user accounts, online learning, new models or retuning. Nothing here changes a reported number. No test score is computed or re-read to make a choice.

## Frozen inputs

| What | File | Why this one |
|---|---|---|
| Default system | Markov + transformer blend, weight 0.3 on Markov | best hit rate measured (0.361; held on the untouched sittings) |
| Transformer | `data/processed/models/sasrec_128.pt` (seed 0) | the run every seed-0 table uses; the seeds differ by about 0.003 |
| Markov | refit from `data/processed/sessions/train.parquet` (`MarkovProbs`, keep 100) | the same counts the blend was tuned and scored with |
| Also offered, for comparison | Markov alone, transformer alone | the two parts of the blend, so the demo can show where each wins |
| Song names | new `data/processed/catalogue.parquet`, built from `data/processed/listens` | `vocab.parquet` holds only recording ids |

The GRU and the GRU blend are left out: the transformer blend beats the GRU blend on hit rate. The GRU blend keeps the best MRR, so this is a choice for the demo, not a claim that one system is best.

## Steps

Each step ends in a commit. A step is done when its check passes.

1. **Catalogue.** `scripts/build_catalogue.py`: for each of the 100,000 vocabulary recordings, the most frequent (track, artist) among its training-period listens, plus its play count. Check: every vocabulary id has a row; report how many have no name (expected few, because the vocabulary requires a recording id).
   - *Done.* Built as `src/upnext/catalogue.py` rather than a script, so it can be tested. It counts plays exactly as `sessions.py` does and refuses to save if any count differs from `vocab.parquet`; none did. All 100,000 recordings have a track and an artist. 86,868 arrive with a single spelling, and for the other 13,132 the chosen spelling covers a median of 96% of plays. 119 recordings have no spelling with half their plays, mostly long titles credited to several artists. 3,148 recordings share their (track, artist) name with another recording, so song search in step 3 must show more than the name: plays, and the recording id on request. Takes 6 seconds.
2. **One recommender object.** `src/upnext/serve.py`: loads the transformer, fits or loads Markov, loads the catalogue, and answers `recommend(history_ids, k, system)`. Rules:
   - Unknown recording ids are dropped and listed back, not an error.
   - Only the last 50 songs are used, the longest sitting the models were trained on.
   - An empty history (or none known) falls back to popularity, and says so.
   - Each result carries its Markov probability, its transformer probability and whether it followed the last song in training ("seen pair"). That is what lets the demo show the slice finding.
   - Check, the important one: for 1,000 test prefixes, `serve.recommend` returns the same top 20, in the same order, as the evaluation code (`Blend.recommend`, `MarkovNext`, the transformer's `recommend`). Done means identical lists for all three systems. Nothing is chosen from these prefixes, so using test sittings does not touch the study's results.
   - *Done.* `src/upnext/serve.py`, checked by `scripts/check_serve.py` (`reports/serve_check.json`). The evaluation scored each sitting in one pass and the service sees one prefix at a time, which could in principle swap near-tied songs, so the check was allowed to pass on swaps with a score gap below 1e-5. None were needed: all 1,000 lists were identical for all three systems, and so was the full path from recording ids to named results. A unit test repeats the comparison on synthetic data. Start-up takes 11 seconds, 10 of them fitting the three Markov tables (ranking, blend term, all followers). That is at the 10-second line in the decision below; refitting is kept, because a saved table is one more file that could fall out of step with `train.parquet`. Peak memory in the check was 1.6 GB, but the check holds a second copy of the evaluation objects; step 5 measures the service alone.
3. **HTTP API.** `src/upnext/api.py` with FastAPI and uvicorn, as a new optional extra `serve`. Endpoints:
   - `GET /health`: models loaded, their files and the blend weight.
   - `GET /songs?q=...`: search the catalogue by track or artist, top 20 by plays.
   - `POST /recommend`: body `{"history": [recording ids], "k": 20, "system": "blend" | "markov" | "transformer"}`; returns the ranked songs with names, both probabilities and the seen-pair flag, plus any dropped ids.
   - Check: tests with FastAPI's test client on the synthetic data (`synth_sessions`) so they run without the real dump; the existing 15 tests still pass.
   - *Done.* `src/upnext/api.py`, run with `.venv/bin/python -m upnext.api`. FastAPI 0.128 and uvicorn 0.39 install on Python 3.9 as the `serve` extra; httpx, for the test client, joined the `dev` extra. Requests are checked by the request model: `k` from 1 to 100, `system` one of the three, at most 1,000 ids; anything else is a 422. Interactive docs at `/docs`. The test builds a tiny synthetic transformer and checks every endpoint, including that `/recommend` returns the same list as `serve.ranked` for each system. All 18 tests pass. On the real models the service started in 11.5 seconds and answered all three endpoints. One thing the demo must explain: after "Creep" all three systems put "Creep" first, because replays count as correct in this study (README, "Decisions still open").
4. **Demo page.** One static HTML page served by the API, no build step. Two modes:
   - *Build a sitting:* search songs, add them in order, see the next 20 from each system side by side, with the seen-pair flag shown.
   - *Replay a sitting:* step through a test sitting song by song and show where the real next song ranked under each system. Test sittings, because Markov was fitted on the training sittings and would look unfairly good on them. This is the slice analysis made visible: on seen pairs Markov usually ranks it higher, on unseen pairs only the transformer can.
   - Check: open it in the browser, run both modes, screenshot for the README.
   - *Done.* `src/upnext/static/demo.html`, served at `/` with no build step and no outside requests. Replay needed one endpoint beyond the three planned: `GET /replay?sitting=N` (random sitting of 5 to 15 songs if none is given), which ranks each step with the same `serve.ranked` the check covered. The page shows the measured hit rates on the untouched sittings (0.333, 0.339, 0.357) above any list, tags each song as a seen pair, new pair or replay, and in replay marks each system's rank of the real next song, or a dash for a miss. Song names are inserted as text, never as HTML. The test now also covers `/` and `/replay`: every step's rank matches `serve.ranked`. Tried in the browser on the real models: a 7-song replay takes about 0.07 seconds. Screenshots: `docs/img/demo_build.jpg`, `docs/img/demo_replay.jpg`.
   - Seen while trying it: after "No Surprises" (Radiohead) then "One More Time" by ALPHA DRIVE ONE, Markov and the blend fill the list with ALPHA DRIVE ONE (seen pairs), while the transformer offers Radiohead songs that never followed that song in training (new pairs). One example, not evidence, but it is the slice finding in a form anyone can see.
5. **Measure.** On the laptop CPU, two threads, as for the other runs: load time, memory after load, and latency (median and 95th percentile) of `/recommend` over the 1,000 prefixes from step 2, per system. Report in the README.
   - *Done.* `scripts/measure_api.py` starts the service as its own process and times it from outside, one request at a time over HTTP (`reports/api_timing.json`). Ready 12.5 seconds after launch, 11.6 of them loading. Memory 1.24 GB after start-up and 1.39 GB after all requests. `/recommend` takes a median of about 5 ms and a 95th percentile of about 8 ms for every system, with a slowest single request of 40 ms. The three systems cost the same because every request runs the transformer once, even for Markov, to show its probability next to each song. `/replay` takes a median of 49 ms (95th percentile 91 ms) for sittings of 5 to 15 songs. Measured on one laptop with nothing else running; numbers from another machine will differ.
6. **Write up.** README section and status row. The abstract and study guide are updated at the next checkpoint, not in this step.
   - *Done.* README section "API and demo", with both screenshots, and the status row. For the next checkpoint: the abstract still lists "an API and demo" as not yet done (`scripts/make_abstract.py`, Limitations), and the study guide still calls them not started (`02_evaluation.md`, `09_research_context.md`, `11_viva_questions.md`). The guide has no chapter on the service yet.

## Decisions to make before step 3

- **FastAPI or the standard library.** Settled in step 3: FastAPI, as the optional `serve` extra.
- **Refit Markov at start-up or save it.** Settled in step 2: refit, 10 seconds.
- **Which seed to serve.** Seed 0 is proposed because every seed-0 table describes it. Any seed would do: they differ by about 0.003.

## Risks

- **Names are messy.** One recording id can carry several spellings. Taking the most frequent is a guess at the canonical name, and the demo should not be read as a catalogue.
- **The demo can mislead.** A hand-built sitting is not a recorded one, and one good-looking list says nothing about hit rate. The page states the measured scores next to the lists.
- **The catalogue is a snapshot** of 15 days and the 100,000 most-played recordings. Songs outside it cannot be asked about, and the page says so.

## Out of scope

Hosting it publicly, cover art or audio, retraining on newer data, personalisation by listener, and the open decisions in the README (repeats, session gap) — the service follows whatever the study uses.
