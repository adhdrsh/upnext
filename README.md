# upnext

Next-song recommendation on real listening logs from [ListenBrainz](https://listenbrainz.org) (open data, CC0).

**Question:** do sequence models (a GRU, then a transformer) beat simple baselines at predicting a listener's next song, and for which listeners?

## Status

| Stage | State |
|---|---|
| Extract the dump to Parquet | done, tested on synthetic data only |
| Sessions and time-based split | done |
| Evaluation with bootstrap confidence intervals | done |
| Baselines: popularity, Markov, session co-occurrence | done |
| Run on the real dump | **not started** |
| GRU4Rec-style model | not started |
| SASRec-style transformer | not started |
| Slice analysis (the project's own angle) | not started |
| API and demo | not started |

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

1. Find the newest directory ending in `-full` on a mirror listed at <https://listenbrainz.org/data> and download `listenbrainz-listens-dump-*.tar.zst`. Check its size first; it is very large.
2. Extract a sample. The archive is streamed, so nothing is unpacked to disk. Each `.listens` file holds a group of whole users, so `--max-files` samples users:

```bash
.venv/bin/python -m upnext.extract path/to/listenbrainz-listens-dump-XXX-full.tar.zst data/processed/listens --since 2026-06-01 --max-files 20
```

3. Build sessions, then score the baselines:

```bash
.venv/bin/python -m upnext.sessions data/processed/listens data/processed/sessions --test-days 14
.venv/bin/python -m upnext.run_baselines data/processed/sessions --k 20
```

`extract_stats.json` reports how many listens had no recording id, and `session_stats.json` reports what survived filtering. Both numbers belong in the write-up.

## Layout

| File | What it does |
|---|---|
| `src/upnext/extract.py` | dump (JSON lines) to slim Parquet |
| `src/upnext/sessions.py` | sessions, vocabulary, train/test split |
| `src/upnext/evaluate.py` | hit@K, MRR@K, bootstrap intervals |
| `src/upnext/baselines.py` | the models a neural net has to beat |
| `src/upnext/run_baselines.py` | fits and scores all baselines |
| `src/upnext/synth.py` | fake listens in the real format |

## Decisions still open

- **Repeats:** replays currently count as correct predictions. `--collapse-repeats` removes immediate replays. Choose one and state it.
- **Session gap:** 30 minutes is a convention, not a fact. Check the gap distribution on real data.
- **Slice:** niche versus mainstream listeners, repeat listening, or time of day.
