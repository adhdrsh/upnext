# upnext

Next-song recommendation on real listening logs from [ListenBrainz](https://listenbrainz.org) (open data, CC0).

**Question:** do sequence models (a GRU, then a transformer) beat simple baselines at predicting a listener's next song, and for which listeners?

## Status

| Stage | State |
|---|---|
| Extract the dump to Parquet | done; format checked against real dump files |
| Sessions and time-based split | done |
| Evaluation with bootstrap confidence intervals | done |
| Baselines: popularity, Markov, session co-occurrence | done |
| Run on the real dump | done for the baselines (see below) |
| GRU4Rec-style model | first attempt done; loses to Markov, not yet tuned |
| SASRec-style transformer | not started |
| Slice analysis (the project's own angle) | not started |
| API and demo | not started |

## First results on real data

Daily dumps of 22 November to 7 December 2026: 285 million plays from 51,330 users, most of them imported history from earlier years. The experiment uses the 15 days that the dumps cover fully.

| Setting | Value |
|---|---|
| Window | 22 Nov to 6 Dec 2026 (UTC), 24.9 million plays after removing duplicates |
| Plays with a song id | 18.7 million (75%) |
| Vocabulary | the 100,000 most-played songs in the training period |
| Sessions | 30-minute gap, 2 to 50 plays; median length 5 |
| Train | sessions starting before 4 Dec: 573,188 sessions, 5.7 million plays, 43,437 users |
| Test | sessions starting 4 to 6 Dec: 131,571 sessions; scores use a random 20,000 of them |
| Repeats | kept; 19% of test targets already appeared earlier in the same session |

| Model | Hit rate at 20 | 95% interval | MRR at 20 | 95% interval |
|---|---|---|---|---|
| Popularity | 0.019 | 0.018 to 0.021 | 0.006 | 0.006 to 0.007 |
| Session co-occurrence | 0.297 | 0.292 to 0.302 | 0.131 | 0.128 to 0.134 |
| Markov (previous song only) | 0.337 | 0.331 to 0.342 | 0.229 | 0.224 to 0.233 |

Markov beats co-occurrence on hit rate by 0.040 (paired interval 0.036 to 0.044).

### GRU, first attempt

Embedding 64, hidden 128, Adam at 0.001, batch 256, sampled softmax with 2,000 random negatives plus in-batch targets, 8 epochs (27 minutes on two CPU cores). Scored on the same 20,000 test sittings.

| Model | Hit rate at 20 | 95% interval | MRR at 20 | 95% interval |
|---|---|---|---|---|
| Markov | 0.337 | 0.331 to 0.342 | 0.229 | 0.224 to 0.233 |
| GRU | 0.264 | 0.259 to 0.269 | 0.187 | 0.183 to 0.191 |

GRU minus Markov on hit rate: -0.073 (paired interval -0.076 to -0.070). **The untuned GRU is clearly worse than the one-line Markov baseline.**

Checked that this is not a scoring bug: on validation sittings from the training days, scored the same way, the GRU gets 0.299 and Markov 0.378. Markov also leads at every sitting length. The 0.365 printed during training is per prediction, not per sitting, so it is not comparable with the table.

About 46% of next-song pairs in the test days were already seen in training, which is what Markov exploits by pure lookup.

Limits of these numbers: the vocabulary cap and the song-id requirement keep only about 28% of plays in the window, so they describe popular, well-catalogued music; and the test period is three days.

Reproduce with:

```bash
.venv/bin/python -m upnext.sessions data/processed/listens data/processed/sessions --since 2026-11-22 --until 2026-12-07 --split-date 2026-12-04
.venv/bin/python -m upnext.run_baselines data/processed/sessions --k 20
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## Try the pipeline on fake data

```bash
.venv/bin/python -m upnext.synth data/raw/synth --users 400
.venv/bin/python -m upnext.extract data/raw/synth data/processed/synth_listens
.venv/bin/python -m upnext.sessions data/processed/synth_listens data/processed/synth_sessions --min-plays 3
.venv/bin/python -m upnext.run_baselines data/processed/synth_sessions --k 10
```

## Run on the real data

The project uses the daily ("incremental") dumps in Parquet form, about 11 GB for the 15 days the mirror keeps. The full dump is about 246 GB.

1. Download the daily Parquet dumps. Re-running resumes and skips finished files:

```bash
bash scripts/download_incremental.sh data/raw/incremental
```

2. Slim them down to user, time and song id:

```bash
.venv/bin/python -m upnext.extract_parquet data/raw/incremental data/processed/listens
```

3. Build sessions, then score the baselines:

```bash
.venv/bin/python -m upnext.sessions data/processed/listens data/processed/sessions --test-days 14
.venv/bin/python -m upnext.run_baselines data/processed/sessions --k 20
```

`extract_stats.json` reports how many listens had no recording id, and `session_stats.json` reports what survived filtering. Both numbers belong in the write-up.

## What the real dumps look like

Checked against the dumps of November and December 2026; the official documentation differs on some points.

- **Two formats:** every dump comes as JSON lines (`listenbrainz-listens-dump-*.tar.zst`) and as Parquet (`listenbrainz-spark-dump-*.tar`).
- **Song ids:** the Parquet form has `recording_mbid`, the id matched by ListenBrainz. In the JSON form only about 1% of listens carry an id, so use Parquet.
- **Play time:** the JSON dump calls it `timestamp`; the API calls it `listened_at`.
- **Full JSON dump layout:** `listens/<year>/<month>.listens`, starting in 2002, so recent months are at the end of the archive.
- **Daily dumps contain old plays:** they hold whatever was submitted that day, including imported listening history from years ago. Choose the train/test cutoff from the distribution of play dates, not from the dump dates.

`upnext.extract` reads the JSON form and is kept for reference; it accepts `-` to read an archive from stdin.

## Layout

| File | What it does |
|---|---|
| `scripts/download_incremental.sh` | downloads the daily Parquet dumps |
| `src/upnext/extract_parquet.py` | Parquet dumps to slim Parquet (the one to use) |
| `src/upnext/extract.py` | JSON-lines dumps to slim Parquet |
| `src/upnext/sessions.py` | sessions, vocabulary, train/test split |
| `src/upnext/evaluate.py` | hit@K, MRR@K, bootstrap intervals |
| `src/upnext/baselines.py` | the models a neural net has to beat |
| `src/upnext/run_baselines.py` | fits and scores all baselines |
| `src/upnext/synth.py` | fake listens in the real format |

## Decisions still open

- **Repeats:** replays currently count as correct predictions. `--collapse-repeats` removes immediate replays. Choose one and state it.
- **Session gap:** 30 minutes is a convention, not a fact. Check the gap distribution on real data.
- **Slice:** niche versus mainstream listeners, repeat listening, or time of day.
