# upnext

Can a neural network guess the next song you'll play better than a simple lookup table?

**[Try the demo](https://huggingface.co/spaces/adhdrsh/upnext)**: pick a song and see what Markov, a transformer and their blend would play next.

Papers on next-item recommendation keep finding that, once everything is scored fairly, neural sequence models struggle to beat plain counting methods. upnext tests that claim on [ListenBrainz](https://listenbrainz.org), an open (CC0) log of what real people listen to. It compares a GRU and a SASRec-style transformer with simple baselines, scores them all the same way, and writes its predictions down before the final test.

## What it found

**A one-line Markov model is hard to beat.** It just recommends whatever most often followed the last song in training.
- A tuned GRU never caught it.
- The transformer passed it, but only just: by about half a point on hit rate in each of three training seeds, while ranking the right song slightly lower.
- **Blending Markov with the transformer works best.**

The table below scores 111,571 test sittings that no earlier decision had seen. All fifteen predictions made in advance held.

| Model | Hit rate at 20 | MRR at 20 |
|---|---|---|
| Popularity | 0.019 | 0.006 |
| Markov (previous song only) | 0.333 | 0.226 |
| GRU, tuned | 0.304 | 0.209 |
| Transformer, 3 seeds | 0.339 to 0.342 | 0.213 to 0.215 |
| Markov + GRU blend | 0.347 | 0.234 |
| **Markov + transformer blend**, 3 seeds | **0.357 to 0.358** | 0.223 to 0.228 |

*Hit rate at 20* is how often the real next song is among the top 20 guesses. *MRR* also rewards putting it near the top.

So the published finding holds for the GRU. For the transformer, narrowly, it does not.

### Where the transformer earns its place

The two systems are good at different things, which is why the blend wins. Each gap below is the transformer's score minus Markov's, across the three seeds:

| Situation | Transformer minus Markov |
|---|---|
| The next song had followed the last one in training | −0.073 to −0.064 |
| The pair was never seen in training, so Markov almost never finds it | **+0.057 to +0.058** |
| 1 song heard so far | −0.009 to −0.007 |
| 10 or more songs heard so far | **+0.017 to +0.021** |

Markov owns the pairs it has seen. Among these systems, only the transformer and the blends ever find a song that never followed the last one, and the transformer gets better the more of the sitting it has heard.

### Beyond the 100,000 most-played songs

The main study only recommends from the 100,000 most-played songs, yet 40% of real next songs fall outside them. A later stage opened the task to all 2.1 million songs heard in training. As before, its predictions were fixed in advance, and it was scored on 20,000 test sittings:

| System | Hit rate at 20 |
|---|---|
| The 100,000-song blend above | 0.199 |
| A transformer over the 425,461 songs played five or more times | 0.250 |
| Markov over every song | 0.287 |
| **Hybrid: Markov over every song + that transformer** | **0.307** |

The hybrid beats Markov by 0.021, with a paired interval of +0.020 to +0.022. The demo now serves it.

## How it was measured

- **Data:** 15 days of listening (22 November to 6 December 2026), 24.9 million plays.
- **Sittings:** each listener's plays are cut into sittings wherever there is a gap of more than 30 minutes. The real gaps were measured first: most are about one song long, and by 30 minutes the distribution has flattened out.
- **Train and test:** sittings that start before 4 December are used for training, and the last three days for testing. Nothing is split at random, so no model sees the future.
- **Scoring:** at every position in a test sitting, each system names its top 20 for the next song. Each sitting counts once. Confidence intervals come from resampling sittings, and differences between systems are paired.
- **Replays count:** playing a song again is real behaviour, so a replay counts as a correct guess. 19% of answers are replays. Leaving them out roughly doubles the transformer's lead over Markov, so counting them does not flatter it.
- **Predictions first:** before each final test, the predictions were committed to git, then the test was scored once.

## How it fits together

```mermaid
flowchart TD
    subgraph data["Data"]
        dl["ListenBrainz daily dumps<br/>download_incremental.sh"] --> ex["Slim listens<br/>extract_parquet.py"]
        ex --> se["Sittings and time split<br/>sessions.py"]
    end

    subgraph study["The study: 100,000 most-played songs"]
        base["Baselines: popularity, co-occurrence, Markov<br/>baselines.py"]
        nn["GRU and SASRec-style transformer<br/>gru.py, sasrec.py"]
        bl["Markov + neural blend<br/>blend.py"]
        ev["Hit rate and MRR at 20, bootstrap intervals<br/>evaluate.py, slices.py, run_fresh.py"]
        base --> bl
        nn --> bl
        base & nn & bl --> ev
    end

    subgraph open["The open task: all 2.1 million songs"]
        names["Name index of every song<br/>names.py, resolve.py"]
        mt["Markov over every song<br/>markov_table.py"]
        hy["425,461-song transformer + Markov hybrid<br/>open_task.py, open_hybrid.py"]
        mt --> hy
    end

    subgraph serving["Serving"]
        api["FastAPI service and demo page<br/>serve_open.py, api.py, demo.html"]
        st["Static copy: precomputed answers<br/>make_static_demo.py, site/"]
        hf["Hugging Face Space"]
        api --> st --> hf
    end

    se --> base & nn & mt & hy
    se --> names
    ev --> rep["reports/*.json"]
    hy --> api
    names --> api
```

## Try the demo

**upnext itself can recommend any of the 2.1 million songs heard in training, after a sitting of any length. The online demo cannot: it holds 9,919 starting songs, two songs deep.** Here is why.

- **The full system needs a server.** It runs the transformer on every request and keeps a Markov table over all 2.1 million songs, about 1.1 GB of memory once started, plus model and data files that are not in this repository. Hosting that live means a container with that much memory. On Hugging Face, the free hardware for containers now needs a paid plan, and other hosts need a card. A portfolio demo isn't worth a monthly bill, so it isn't hosted live.
- **So the online copy stores answers instead.** A free static site can't run a model, but it can hold answers the real system computed beforehand. `scripts/make_static_demo.py` asks the full service for every answer the copy needs, and 100 of 100 sampled answers matched the live service exactly.
- **Storing everything is impossible.** Each song is followed by about 16 different songs across the three lists, so every extra song in a sitting multiplies what must be stored by about 16. And the transformer reads the whole sitting, so A → B → C and X → B → C need separate answers. Two songs deep for 9,919 starting songs is already 598 MB and took 73 minutes to build. A third song would be about 10 GB; two songs deep for all 2.1 million starting songs about 125 GB.

**[Online](https://huggingface.co/spaces/adhdrsh/upnext):** the 9,919 starting songs are mostly the most played (at most 10 per artist) plus 500 rarer ones, together 29% of all plays. Each is followed by any song recommended after it, and 150 test sittings can be replayed step by step.

**Locally**, the full version takes any song heard in training, by name or by id, and builds sittings of any length.

![Build a sitting](docs/img/demo_build.jpg)

```bash
.venv/bin/python -m upnext.api --port 8000    # then open http://localhost:8000
```

It needs the processed data and the trained models, which are not in the repository (see below).

## Run it yourself

Set up and run the tests:

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev,models,serve]"
.venv/bin/python -m pytest
```

Try the pipeline on fake data first:

```bash
.venv/bin/python -m upnext.synth data/raw/synth --users 400
.venv/bin/python -m upnext.extract data/raw/synth data/processed/synth_listens
.venv/bin/python -m upnext.sessions data/processed/synth_listens data/processed/synth_sessions --min-plays 3
.venv/bin/python -m upnext.run_baselines data/processed/synth_sessions --k 10
```

On the real data:
1. Download the daily ListenBrainz dumps (about 11 GB).
2. Slim them down.
3. Build sittings.
4. Score the baselines.

```bash
bash scripts/download_incremental.sh data/raw/incremental
.venv/bin/python -m upnext.extract_parquet data/raw/incremental data/processed/listens
.venv/bin/python -m upnext.sessions data/processed/listens data/processed/sessions --since 2026-11-22 --until 2026-12-07 --split-date 2026-12-04
.venv/bin/python -m upnext.run_baselines data/processed/sessions --k 20
```

The neural models were trained on a free Kaggle GPU, using the notebooks in `notebooks/`. The exact command behind every other number is in [docs/results.md](docs/results.md), next to the number.

## What's where

| Path | What it does |
|---|---|
| `src/upnext/extract_parquet.py`, `sessions.py` | dumps to slim Parquet; sittings, vocabulary and the time split |
| `src/upnext/evaluate.py` | hit rate, MRR and bootstrap intervals |
| `src/upnext/baselines.py` | popularity, Markov and co-occurrence |
| `src/upnext/gru.py`, `sasrec.py` | the GRU and the transformer, with their shared training loop |
| `src/upnext/blend.py`, `slices.py` | the Markov + neural blend, and where each system wins |
| `src/upnext/names.py`, `resolve.py` | finding any song by id or by name |
| `src/upnext/markov_table.py`, `open_hybrid.py` | Markov over every song, and the hybrid |
| `src/upnext/serve_open.py`, `api.py`, `static/demo.html` | the service, the API and the demo page |
| `site/`, `scripts/make_static_demo.py` | the online static copy of the demo |
| `src/upnext/run_*.py`, `scripts/` | the commands behind each report, and checks that the service ranks exactly as evaluated |
| `notebooks/` | GPU training on Kaggle |
| `reports/` | every result as JSON, plus the one-page abstract |
| `docs/` | the full results record and the plan for each stage |

## Limits

- **Popular, well-catalogued music:** keeping only plays with a matched recording id, and the 100,000 most-played songs, keeps about 28% of the plays in the window.
- **A short test window:** three test days in one fortnight say nothing about another month or season.
- **Few training runs:** three seeds for the transformer, and one run each for the GRUs and the wider transformer.
- **No listeners:** it is all offline evaluation. Nothing was tried on real people.
- **One session gap:** the results were not rerun with a gap other than 30 minutes.

## More

- [docs/results.md](docs/results.md): every experiment in the order it was run, with all the tables, the settled design decisions and notes on the raw dumps.
- [reports/upnext_abstract.pdf](reports/upnext_abstract.pdf): the one-page abstract.
- [docs/all_songs_plan.md](docs/all_songs_plan.md), [docs/fresh_test_plan.md](docs/fresh_test_plan.md) and [docs/api_demo_plan.md](docs/api_demo_plan.md): the plan for each stage, with what was done and why.
