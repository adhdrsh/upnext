# Plan: making the recommender work for all songs

Status: **Part 1 (steps 1 to 4) done; Part 2 (steps 5 to 10) done** (12 December 2026). Part 2 is a hybrid (decided 11 December): Markov over every song heard in training (2.1 million), the transformer over the 425,000 songs with 5 or more training plays, blended.

## Why

The models know only the 100,000 most-played recordings of the training period. Everything else is invisible to them: as input, an unknown song is dropped from the history; as output, it can never be recommended. The demo makes this obvious, because most songs a person types in are not there.

## How big the gap is

Measured on the extracted listens, duplicates removed (11 December 2026):

| | Training window (22 Nov to 3 Dec) | Test window (4 to 6 Dec) |
|---|---|---|
| Plays | 19,989,862 | 4,642,327 |
| Plays with a recording id | 15,126,734 (76%) | 3,349,475 (72%) |
| Plays of the 100,000 known songs | 9,272,405 (46%) | 1,980,512 (43%) |
| Distinct recording ids | 2,126,029 | |
| Ids played 5 or more times / 2 to 4 / once | 446,556 / 685,142 / 994,331 | counted with duplicate submissions; deduplicated as the study counts plays: 425,461 / 647,253 / 1,053,315 (step 5) |

- Of test plays that have a recording id, 90% are songs heard at least once in training. The 100,000 known songs cover 59%. So most of the gap is songs the data has seen, just not often enough to make the cut, not songs nobody has played.
- Half the plays of unknown songs that have an id (2.9 of 5.9 million in training) are by an artist who has at least one known song.
- 4.9 million training plays have no recording id at all, only the track and artist text. Of those, 1.5 million are by an artist with a known song.
- The README's "about 28% of plays kept" is a different count: plays that end up in a sitting, after sittings of one song and songs past position 50 are removed. Both numbers are right.

"All songs" cannot be met literally. A song played once in twelve days gives no model anything to learn from. The plan therefore splits the problem in two, and for each part says what "work" means and how it will be measured.

## Part 1: accept any song as input

Goal: a history can contain any song, given as a recording id or as track and artist text, and an unknown song helps instead of being silently dropped. No model is retrained, and the systems' outputs stay within the 100,000 known songs.

1. **A name index for every song.** `src/upnext/names.py` builds, from the training window only:
   - every recording id seen (2.1 million) with its usual track and artist spelling, as `catalogue.py` does for the known songs;
   - a normalised text key for each (track, artist) spelling: lower case, accents and punctuation removed, "feat." credits cut. Each key points to a known song when one exists, chosen by most plays;
   - each artist (normalised) with its known songs, most played first.
   Check: on known songs, the text key finds the right song for at least 95% of training plays that carry an id; report the rate and the collisions.
   - *Done.* `src/upnext/names.py` writes `data/processed/names/` (180 MB; counts in `names_stats.json`). It took 43 seconds, with a peak memory of 6.3 GB of the laptop's 8, so close other programs before rebuilding it.
   - **Coverage.** All 2,126,029 recordings are indexed. They have 3,697,613 distinct text keys, and 112,593 of those point to a known song. 19,953 artists have at least one known song. For the 100,000 known songs, the usual spelling equals `catalogue.py`'s in every case.
   - **Check passed.** On the 8,710,150 training plays of known songs, the text key alone finds the right song 98.4% of the time. The other 1.6% land on another known song with the same key: 2,438 keys are shared by two or more known songs. Most of these are the same song under two recording ids. The largest is "SWIM" by BTS, where one id has 311,857 plays and the other 18,204.
   - **Text rarely rescues a song.** Only 8.2% of the 4,863,128 plays without a recording id match a known song by key, and only 9,470 unknown recording ids do. Unknown songs are mostly songs that are simply not among the 100,000, not other spellings of known ones.
   - **So the artist stand-in matters most.** 715,143 unknown recordings have no key match but are by an artist with a known song. Step 3 measures whether standing them in helps.
   - **One near-miss class seen:** versions and credits in brackets, such as "Normal (Explicit Ver.)" or "Stay Alive (Prod. SUGA of BTS)", keep their own keys by design, because versions can be different songs. A looser key that drops all bracketed text could be one more rule in step 3; it would also merge more different songs, so it needs measuring like the stand-ins.
2. **Resolution rules,** in order: a known recording id; an unknown id or text whose key matches a known song; otherwise, a song by a known artist, which is resolved to an *artist stand-in*; otherwise unknown. The response says how each song was resolved, so nothing is hidden.
   - *Done.* `src/upnext/resolve.py`. A song can be a recording id, track and artist text, or both. A known id wins over any text given with it. An id never heard in training falls back to the text, if any. Each result names its rule: "known", "same name", "artist" or "unknown". For "artist" the stand-in is the artist's most played known song for now; `artist_songs` gives the pool that step 3's other rules pick from.
   - The index is queried through DuckDB rather than loaded into Python dictionaries. On the real index it loads in 1.5 seconds and resolves a history of 10 songs in about 7 ms. 200 random known ids all came back "known", each with the right song.
   - Every recording id in the index, by rule: 100,000 known, 9,470 same name, 715,143 artist, 1,301,416 unknown. `rules_for_all_recordings` gives this table in one call (36 seconds), for step 3.
   - A test covers each rule and both fallbacks, including a request with no text at all. That case first failed on the real index with a type error, and the fix is covered by the test.
   - What the default stand-in looks like: "Wild Flower" by RM, played 37,790 times without a recording id, resolves to RM's most played known song, "LOST!". "Normal (Explicit Ver.)" by BTS resolves to "SWIM", although "NORMAL" is a known song. That is the bracket near-miss from step 1. It is why step 3 measures stand-ins against dropping, and why a looser key is worth trying there.
3. **Is a stand-in better than dropping the song? Measured, not assumed.** Today `sessions.py` removes unknown songs before a sitting is used, so the study never asked this. Rebuild the sittings keeping unknown songs in place as context, with the same answers to predict: only known songs are scored, as now. Then compare, for Markov, the transformer and the blend:
   - **drop:** remove unknown songs from the history (what the service does today);
   - **artist stand-in, most played:** replace each with its artist's most played known song;
   - **artist stand-in, mean embedding:** for the transformer only, use the average embedding of the artist's known songs. This needs a small change to how the model reads its input.
   The rule is chosen on validation sittings. Then it is confirmed once on a test sample, with the predictions written down and committed first, as for the untouched sittings. If no stand-in beats dropping, the service keeps dropping and the plan says so.
   - *Sittings with unknown songs kept.* `src/upnext/context.py` writes `data/processed/context/` (287 MB). It holds the same 573,188 training and 131,571 test sittings as today, with their 2,958,504 and 680,761 unknown plays back in place. 61% of training sittings had at least one. The known songs of every sitting equal `train.parquet` and `test.parquet` exactly; the build checks this and stops if not.
     - Two details had to match `sessions.py`. Plays with the same timestamp have no defined order there, so their order is taken from the existing files (118,372 plays). A tie at the 50-song cut also decides which song was kept (1,121 plays dropped).
   - *Scorer.* `src/upnext/standin.py`. The questions are the study's own: every known song after the first in a sitting. Only the history changes. As in the service, it is cut to the last 50 songs, and the blend uses the service's weight, 0.3, with the seed-0 transformer. The transformer can now take a replacement input vector (`SASRecModel.states(..., replace=...)`), which the mean-vector rule needs. Resolution uses only the training window's name index.
   - *Check passed.* With "drop", the blend scores 0.40256 on the 5,000 validation sittings. That is exactly the blend report's validation score at weight 0.3, and the transformer alone matches its weight-0 score too.
   - **Validation result (5,000 sittings, 43,919 questions; `reports/standin_val.json`).** Of their 73,581 plays, 323 unknown plays matched a known song by name, 14,155 got an artist stand-in, and 10,184 stayed unknown. 20,715 questions had a stand-in somewhere in their history. Hit@20 per sitting, with the paired difference from "drop" and its 95% interval:

     | Rule | Markov | Transformer | Blend |
     |---|---|---|---|
     | drop (today) | 0.3783 | 0.3781 | 0.4026 |
     | name | 0.3790 (+0.0007, +0.0001 to +0.0015) | 0.3783 (+0.0002, −0.0004 to +0.0009) | 0.4031 (+0.0006, −0.0002 to +0.0014) |
     | artist, most played | 0.3550 (−0.0233, −0.0274 to −0.0194) | 0.3621 (−0.0160, −0.0199 to −0.0121) | 0.3846 (−0.0180, −0.0219 to −0.0141) |
     | artist, mean vector | 0.3550 (as above) | 0.3711 (−0.0070, −0.0105 to −0.0036) | 0.3940 (−0.0086, −0.0122 to −0.0050) |

   - **Reading.** Artist stand-ins hurt every system. The damage is largest right after the unknown song: on the 7,996 questions that come straight after an unknown play, Markov falls from 0.184 to 0.096, because the stand-in is usually not what was playing. The mean vector halves the transformer's loss but does not remove it. Same-name matches help very slightly, which fits their being the same song under another id; for the blend the gain is within noise.
   - **Rule chosen:** "name". The service uses same-name matches as the song and drops songs known only by their artist, saying so in the response. Artist stand-ins are not used.
   - **Predictions for the one test run, fixed before it** (the study's 20,000-sitting test sample, blend at weight 0.3; run with `--split test --out reports/standin_test.json`):
     1. With "drop", the blend's test hit@20 equals the blend report's exactly (`_check.equal` is true).
     2. Artist stand-ins, most played, lower the blend's hit@20: the paired difference from "drop" and its whole 95% interval are below 0.
     3. Artist stand-ins, mean vector, also lower it: the difference and its whole interval are below 0.
     4. For the transformer, the mean vector loses less than the most-played stand-in: its difference from "drop" is the larger (less negative) of the two.
     5. "name" changes the blend's hit@20 by between −0.002 and +0.003 (the point estimate).
     If 2 or 3 fails, the service still drops artist-only songs, and this plan reports the failure as it is.
   - **Test result: all five predictions held** (`reports/standin_test.json`; predictions committed in `8e8ae5a` before the run). The run covers 20,000 sittings and 171,170 questions. Their unknown plays resolved as 1,315 same name, 52,985 artist and 47,803 unknown. 82,220 questions had a stand-in in their history, and 32,346 came straight after an unknown play. Hit@20, with the difference from "drop" and its 95% interval:

     | Rule | Markov | Transformer | Blend |
     |---|---|---|---|
     | drop (today) | 0.3367 | 0.3419 | 0.3615 |
     | name | 0.3365 (−0.0001, −0.0005 to +0.0002) | 0.3421 (+0.0002, −0.0001 to +0.0006) | 0.3615 (+0.0000, −0.0003 to +0.0004) |
     | artist, most played | 0.3193 (−0.0173, −0.0191 to −0.0156) | 0.3313 (−0.0106, −0.0122 to −0.0088) | 0.3495 (−0.0120, −0.0136 to −0.0102) |
     | artist, mean vector | 0.3193 (as above) | 0.3378 (−0.0040, −0.0057 to −0.0023) | 0.3571 (−0.0043, −0.0059 to −0.0028) |

     1. Held: with "drop", the blend scores 0.36149, exactly the blend report's test score.
     2. Held: the most-played stand-in lowers the blend by 0.0120, with the whole interval below 0.
     3. Held: the mean vector lowers it by 0.0043, with the whole interval below 0.
     4. Held: for the transformer, the mean vector loses 0.0040 against the most-played stand-in's 0.0106.
     5. Held: "name" changes the blend by +0.00005, inside −0.002 to +0.003.

     MRR tells the same story: every artist rule is below "drop" for every system. The losses are smaller than on validation (blend −0.012 against −0.018) but go the same way.
   - **Conclusion.** Guessing a song from its artist makes recommendations worse, and the more a system leans on the last song, the worse it gets. The service keeps dropping songs known only by their artist. It uses same-name matches, which are harmless and let a song typed as text count. An artist's songs remain useful as a *search* aid, but not as model input.
4. **Service.** `serve.py` and `/recommend` accept `{"recording_id": ...}` or `{"track": ..., "artist": ...}` items and report the resolution of each. `/songs` searches all 2.1 million recordings and marks which ones can be recommended. The demo shows unknown songs in the sitting with their resolution. Repeat `check_serve.py` on known songs to show nothing changed for them; add tests for each resolution path.

   - *Done.* `serve.py` resolves each history item with `resolve.py` by the rules step 3 chose. "known" and "same name" items are used; "artist only" and "unknown" items are skipped. Every response lists each item's rule and a note on why, plus the known song used, or the usual name of an unknown id. `dropped` still lists what was skipped. Without the name index (`--names none`), the service accepts known ids only, as before.
   - `/recommend` accepts a recording id string, or an object with `recording_id` and/or `track` and `artist`; an object with neither is refused with 422. `/songs` searches all 2,126,029 recordings and marks each `recommendable`. `/health` reports `searchable_songs`.
   - The demo tags songs that cannot be recommended in search results. In the sitting, it marks same-name matches and greys out skipped songs, with the reason on hover. Screenshot: `docs/img/demo_any_song.jpg`.
   - *Check passed.* With the name index loaded, `check_serve.py` again finds all three systems identical to the evaluation code on 1,000 test prefixes. The recording-id path is identical too, with every id resolved as "known".
   - *A bug found live:* the demo sends its three requests at once, and they shared one DuckDB connection across the API's threads. One request failed with a server error. The resolver now gives each thread its own cursor, and a test sends 200 requests from 8 threads.
   - *Speed and memory* (`reports/api_timing.json`): ready in 14.1 s. Memory is 1.16 GB after start-up and 1.55 GB after the requests. `/recommend` takes a median of about 12 ms by id (it was 5 ms), and 27 ms when the same histories are given as text; all 1,000 text histories resolved fully. Search over 2.1 million songs takes a median of 175 ms.
   - *Limits kept:* search matches the track or the artist, not both at once. Plays that never had a recording id (such as RM's "Wild Flower", 37,790 plays) cannot be found by search, though their text can be given as input and then resolves as "artist only".
   - Tests: one new test covers every rule through the service and the API, search marking, literal wildcards, 422 on an empty item, and concurrent requests. 25 tests pass.

Done when the service accepts any song, says what it did with it, and the README reports whether stand-ins help, with numbers. **Done.**

## Part 2: recommend beyond the 100,000, as a hybrid

Goal: any song heard in training, 2,126,029 of them, can be recommended, and each part of the system works where the data supports it:

- **Markov over all 2.1 million songs.** It is only counts, so it costs about 100 MB and no training. Any song that ever followed another can come back as a recommendation.
- **The transformer over the 425,461 songs with 5 or more training plays** (446,556 before duplicate submissions were removed; see step 5). Below that, a song gives the model too few examples to learn from.
- **A blend of the two,** weight tuned on validation. A song outside the transformer's vocabulary gets no model probability, so it ranks on its Markov share alone.

**Why a hybrid and not the transformer over everything.** Measured on consecutive test plays with an id, within 30 minutes (11 December), by how often the next song was heard in training:

| The song that came next | Share of answers | Followed the previous song at least once in training | As a share of all answers |
|---|---|---|---|
| One of today's 100,000 | 59.6% | 56.8% | 33.9% |
| 5+ plays, outside the 100,000 | 17.2% | 30.9% | 5.3% |
| 2 to 4 plays | 8.9% | 21.8% | 1.9% |
| 1 play | 4.9% | 14.4% | 0.7% |
| Never heard in training | 9.5% | 0% | 0% |

The last column is an upper bound on what a lookup table could reach, not a hit rate. The bands were counted before duplicate submissions were removed, so their edges are slightly off; step 6 measures the ceilings again on the real open sittings. Going from 100,000 to the 447,000 songs with 5+ plays (as counted then) brings most of the reachable gain (5.3 of 7.9 points). The 1.7 million rarer songs add 2.6 points between them. A transformer over all 2.1 million would need a new sampled training loss, a 2.2 GB model and days of GPU time per run, to learn about songs it has seen a few times. Markov reaches those songs for almost nothing.

This is a new task with a larger answer space, so its numbers are reported separately. **No number in the existing tables changes.**

5. **One id space and two sets of sittings.** Build both with `sessions.py`, from the same listens and window, with no size cap:
   - **open sittings:** every song with a recording id, vocabulary = every song heard in training (`--min-plays 1`, 2,126,029 songs). These are what every system is scored on, and what Markov is counted from.
   - **transformer sittings:** vocabulary = songs with 5 or more training plays (`--min-plays 5`, 425,461 songs), the same way today's sittings are built with a cap of 100,000.
   Both vocabularies are ordered by plays, so the transformer's 425,461 ids are exactly the first 425,461 of the open ids, and the 100,000 known songs are the first 100,000. A check asserts this, song by song, because the blend depends on it. When the transformer reads an open sitting, songs outside its vocabulary are dropped from its input, or handled by whichever rule Part 1 picks (Part 1 picked dropping).
   - *Done.* Built with `sessions.py` into `data/processed/sessions_open/` (125 MB) and `data/processed/sessions_5/` (53 MB), with the same window and split as today: `--since 2026-11-22 --until 2026-12-07 --split-date 2026-12-04`, `--vocab-size 3000000` (no cap), and `--min-plays 1` or `5`. Each took under 20 seconds.
   - *Correction:* 425,461 songs have 5 or more training plays, not 446,556. The earlier count included plays submitted twice, which `sessions.py` removes. `names.py` gives the same 425,461 / 647,253 / 1,053,315 split, and the total of 2,126,029 is unchanged. Sizes below are corrected to match.
   - *Sittings.* Open: 812,469 training and 181,149 test sittings (10.1 and 2.1 million plays). Transformer: 715,549 and 161,812 (8.0 and 1.7 million). Today's: 573,188 and 131,571 (5.7 and 1.3 million). Keeping more songs keeps more sittings, and longer ones. All three use the same split time and the same 30-minute gap.
   - *Check passed* (`scripts/check_vocab_alignment.py`, `reports/open_vocab_check.json`). Song by song, the transformer's ids are exactly the first 425,461 open ids, and today's 100,000 are the first 100,000, with the same play counts. The transformer's vocabulary is exactly the open songs with 5 or more plays. Every id in all three sets of sittings is within its vocabulary.
6. **The open task and its ceilings.** Score a fixed random 20,000 of the open test sittings (seed 0). They are not the same 20,000 as in the main tables, because the sittings differ. Report the share of answers each vocabulary could reach at best (100,000, 425,000, 2.1 million). Then score the starting point, today's systems unchanged, which get zero on every answer outside the 100,000: Markov, the transformer and the blend, all at 100,000 songs.
   - *Done.* `src/upnext/open_task.py`, `reports/open_start.json`. The sample is a fixed 20,000 of the 181,149 open test sittings (`sample_sessions`, seed 0), with 213,759 questions. The starting point reads each history as the service does after Part 1. A known song is used, and a song outside the 100,000 is replaced by its same-name match if it has one; 9,470 open ids have such a match. Any other song is dropped, only the last 50 used songs count, and with none left the most played songs are offered. 30,837 questions (14%) had no usable song before them. A test covers each path on a hand-made sitting.
   - **Where the answers are.** 59.9% of questions have their answer among the 100,000, 22.2% among songs 100,001 to 425,461, and 17.9% further out. Averaged per sitting, as hit rate is, the best a system could reach is 0.563 at 100,000 songs, 0.797 at 425,461, and 1.0 at 2.1 million.
   - **Outside even the open task:** 9.5% of test-period plays with a recording id (319,713 of 3,348,197) are songs never heard in training. They are not in the open sittings, so no system here can predict them.
   - **The starting point** (hit@20 per sitting, 95% interval; MRR@20):

     | System, at 100,000 songs | Hit@20 | MRR@20 |
     |---|---|---|
     | Markov | 0.187 (0.183 to 0.191) | 0.128 |
     | Transformer | 0.191 (0.187 to 0.195) | 0.121 |
     | Blend | 0.199 (0.195 to 0.204) | 0.128 |

     On questions whose answer is among the 100,000, they score 0.391, 0.406 and 0.421. That is higher than the study's 0.337 to 0.361, probably because these questions skip the answers no 100,000-song system could reach; this was not tested. Every answer beyond the 100,000 is a miss, so the starting point uses about a third of the 0.563 ceiling and a fifth of what the hybrid could reach. The order of the three systems is the same as in the study.
7. **Markov over all songs, saved.** Count song pairs over the open training sittings once, in DuckDB, and save them as a sorted table of (song, next song, count). That is 7.9 million pairs, about 100 MB. Ranking must equal `MarkovNext` fitted on the same sittings; check this on a sample. Score it, with popularity over all songs, on the open task: how much of the ceiling does a lookup table reach, and how many of its hits fall outside the 100,000 and outside the 425,000?
   - *Done.* `src/upnext/markov_table.py` counts pairs in DuckDB and writes `data/processed/markov_open/`. That took 2 seconds; the table is 34 MB. The open training sittings have 9,276,200 transitions, which make 6,517,854 distinct pairs (the plan's 7.9 million counted raw plays within 30 minutes, before sittings were cut). 1,822,603 songs have at least one follower. `MarkovTable` loads the table into flat arrays in 0.4 seconds and answers like `MarkovNext`.
   - *Ties.* `MarkovNext` breaks ties by the order a pair first appeared, because `Counter.most_common` keeps insertion order. The table stores each pair's first appearance and ranks by count, then that, so the order is the same, not just the set.
   - *Check passed* (`scripts/check_markov_table.py`, `reports/markov_table_check.json`). `MarkovNext` was fitted on the same 812,469 open training sittings; that takes 12 seconds and about 1.3 GB. On 2,000 random prefixes from test sittings and 2,000 from training sittings, the two gave the same top 20 in the same order every time. Their most-played lists are identical too. A unit test does the same on synthetic data, including a `keep` of 3 that cuts through ties.
   - **Result on the open task** (`scripts/score_open_markov.py`, `reports/open_markov.json`; the same 20,000 sittings and 213,759 questions as step 6):

     | System | Hit@20 (95% interval) | MRR@20 |
     |---|---|---|
     | Markov over all songs | 0.287 (0.281 to 0.292) | 0.211 |
     | Popularity over all songs | 0.014 | 0.004 |
     | Best of today's systems (blend, step 6) | 0.199 (0.195 to 0.204) | 0.128 |

     - **A lookup table over every song beats every system at 100,000 songs by a wide margin:** +0.087 hit@20 over today's blend and +0.100 over today's Markov. The intervals are far apart; the difference is not paired, because step 6 kept only summaries.
     - It hits 38.4% of answers among the 100,000, 30.1% of answers from 100,001 to 425,461, and 20.0% of answers beyond. Of its 71,163 hits, 30.9% are songs outside the 100,000, and 10.8% are outside the transformer's 425,461. Those are the hits Markov alone brings to the hybrid.
     - On answers among the 100,000 it scores 0.384, slightly below today's Markov (0.391). The likely reason is that its followers now include rarer songs that crowd out known ones; this was not tested.
     - It reaches about half of its 0.563-at-100,000 ceiling, or about a third of the 0.797 the hybrid could reach at best. The transformer must earn its place on top of this, not on top of step 6's starting point.
8. **The transformer over 425,461 songs, on Kaggle.** Width 128, seed 0, the same settings as today, trained on the transformer sittings.
   - **Exact softmax, as today.** The output layer grows 4.5 times, to 57 million weights. Each song table is about 230 MB, and with Adam's state training holds under 2 GB, far inside a 16 GB GPU.
   - **Time.** The width-128 run took 248 seconds an epoch. 4.5 times the songs, and about 1.3 times the plays, gives roughly 25 minutes an epoch, so about 7 to 8 hours to its usual stopping point. That fits Kaggle's 12-hour limit, but not by much. The notebook prints the first epoch's time and the projected total. If the projection is over 11 hours, the run continues in a second session. Today's checkpoint saves only the best weights, so resuming needs a small addition first: save the optimiser state and epoch too, add a `--resume` flag, and test that a resumed run matches an uninterrupted one on synthetic data.
   - **Fallback only:** if exact training will not fit at all, use sampled softmax with popularity-drawn wrong songs and a correction for how they were drawn (the "logQ correction"). First test it at 100,000 songs, where the exact result is known (best validation hit rate 0.4494). Not planned unless needed.
   - **Scoring** on the Kaggle GPU: every one of the 425,461 songs at every question, exact, on validation and on the open test sample.
   - *Preparation* (`notebooks/train_open_gpu.ipynb`, `dist/upnext_open.zip` from `scripts/make_open_bundle.sh`, 136 MB):
     - **Resume and a time budget** (`gru.py`; `run_sasrec --resume FILE --max-hours H`). The full training state is written after every epoch: weights, optimiser, random states, early-stopping counters and history. Training pauses before an epoch that would end past the budget, and continues from the file when the same command is run again. A test pauses a run after one epoch, resumes it, and gets exactly the weights, losses and validation scores of an uninterrupted four-epoch run. At 425,461 songs the state file is 1.76 GB.
     - **A smaller step size: one setting differs from `sasrec_128`.** Scoring every song needs positions × 425,461 numbers per step. The cap of 4,000 positions per step used at 100,000 songs would need about 7 GB for the scores alone, plus as much again for their gradients, on a 16 GB GPU. The cap is now a flag (`--max-positions`), set to 1,000 for this run. A batch of long sittings is split into more, smaller optimiser steps than before, so this run is not the same training recipe as `sasrec_128` in that one respect.
     - **What the run saves for step 9** (`src/upnext/open_hybrid.py`). For every question of the validation sittings and of the open test sample, it saves the transformer's top 100 songs with their probabilities, and its probability for each of the last song's Markov followers (top 100). Those are exactly the blend's candidates, so the weight can be tuned and the blend scored on the laptop. It comes to about 1 KB per question, about 200 MB in all. The transformer alone is scored there too.
     - **How the transformer reads an open sitting:** songs in its 425,461 as themselves, others by their same-name match if they have one (5,557 do), and the rest dropped (`to_model.npy`).
     - **Validation sittings for the blend.** These are the open sittings that hold the transformer's own 5,000 validation sittings, which it never trained on. The two sets are cut from the same plays at the same gaps, so each validation sitting lies inside one open sitting of the same user. Matched by user and start time, every one of the 5,000 contains all of the validation sitting's songs; 4,673 have them in the same order, and the rest differ only by plays sharing a timestamp or by where 50 plays were reached. Markov for tuning is counted without these sittings (`markov_tune/`, 9,214,087 transitions).
     - **Smoke tests on the laptop CPU, at full size.** An untrained 425,461-song model went through the whole scoring path, also from the unzipped bundle, with the same results. A 3,000-sitting training run paused after one epoch and resumed. Unit tests compare the saved parts with the blend's own pieces. 29 tests pass.
   - **Result** (Kaggle T4, 11 to 12 December; `reports/sasrec_425k.json`, `reports/open_transformer.json`; model `data/processed/models/sasrec_425k.pt`, 422 MB).
     - **Training fit in one session.** 15 epochs of 28 to 31 minutes, 7.5 hours in all, close to the plan's estimate; no pause was needed. The best validation hit@20 was 0.382, at epoch 13 (on the transformer's own validation sittings, which hold only songs with 5+ plays). It stopped after two epochs without improvement.
     - **On its own test sittings it no longer beats Markov.** Over 20,000 test sittings of songs with 5+ plays: transformer 0.309, Markov 0.313, a difference of −0.004 (−0.006 to −0.002); MRR −0.021. At 100,000 songs the transformer was ahead by +0.005 (+0.003 to +0.008; `sasrec_128`). Two things changed at once, so the cause is not separated: 4.3 times as many songs, most of them rare, and the smaller optimiser steps.
     - **Alone on the open task** (20,000 test sittings, seed 0): hit@20 **0.250** (0.246 to 0.255), MRR 0.164. That is up from 0.191 for today's transformer (step 6), but below Markov over every song (0.287, step 7). By where the answer falls: 0.405 among the top 100,000 (Markov over every song: 0.384), 0.282 from 100,001 to 425,461 (Markov: 0.301), and 0 beyond, which it cannot name (Markov: 0.200). It is the better system where both can answer only among the most-played songs; the blend in step 9 has to combine the two.
     - **Validation for the blend** (the 5,000 open sittings): 0.298. Those sittings also chose the transformer's best epoch, so they flatter it slightly; they are used only to tune the blend's weight.
     - **The parts are recomputed on the laptop.** Kaggle's scoring and a CPU recomputation from the same model file give the same averages (test hit@20 0.2504 on both; validation 0.2976 on the GPU, 0.2978 on the CPU). Their probabilities differ by about 0.2% of their value (median 0.0002 in the top song's probability), the size of a reduced-precision step somewhere in the GPU path, not of ordinary 32-bit rounding. The gap does not grow with history length, the top song is the same in 99.8% of questions, and the CPU's one-pass reading matches separate passes per prefix to 3e-7, so nothing sees ahead. It only reorders near-ties: 92% to 93% of top-20 sets are identical. Step 9 uses the CPU parts (`data/processed/hybrid/open/`, 385 MB), since the service runs on the CPU; the GPU ones are kept in `open/gpu/`. The 1.76 GB training state was not kept.
9. **The hybrid blend.** Candidates are the transformer's top 100 plus every Markov follower of the last song, across all 2.1 million songs. Score = weight × Markov share + (1 − weight) × transformer probability, which is zero outside its vocabulary. Tune the weight on validation sittings. Before the test sample is scored, write down and commit predictions, as for the untouched sittings:
   - the hybrid beats the uncapped Markov on hit rate;
   - the hybrid beats today's 100,000-song blend on the open task;
   - the share of the hybrid's hits that fall outside the 100,000, with an expected range taken from validation.
   - *Built and tuned* (`src/upnext/open_hybrid.py` `Candidates`, `scripts/score_open_hybrid.py`). The saved transformer parts are rebuilt into each question's candidates in `blend.Blend`'s order: the transformer's top 100, then the last song's Markov followers (top 100) it did not list, about 120 per question. Markov's share is (times the candidate followed the last song) / (times anything did). With no usable history there are no transformer candidates, and short lists are filled with the most played songs, as Markov alone does. Ranks for every weight come from one vectorised pass. Checks:
     - at weight 0 it gives exactly the transformer's own top 20, and with no history exactly Markov alone;
     - on 3,000 random validation questions at weights 0.1, 0.3 and 0.7 it matches a direct per-question blend with no mismatches;
     - a unit test does the same on synthetic data with songs the transformer does not know (30 tests pass).
   - **Validation** (5,000 sittings, 62,113 questions; Markov counted without them; `reports/open_hybrid_val.json`). Hit@20 by weight is flat between 0.15 and 0.35 (0.343 to 0.344) and peaks at **0.25**, which is chosen. Weight 0 is 0.301 and weight 1 is 0.339.

     | System | Hit@20 | MRR@20 |
     |---|---|---|
     | Hybrid, weight 0.25 | **0.344** (0.334 to 0.355) | 0.236 |
     | Markov over every song | 0.323 (0.313 to 0.334) | 0.239 |
     | Hybrid − Markov, paired | **+0.021** (+0.019 to +0.024) | −0.003 (−0.005 to −0.001) |

     - By where the answer falls, hybrid against Markov: 0.431 against 0.398 in the top 100,000; 0.363 against 0.341 from 100,001 to 425,461; 0.119 against 0.121 beyond, where only Markov can name songs.
     - 30.8% of the hybrid's hits are outside the 100,000 (28.6% to 32.9%), and 6.3% outside the 425,461. Markov's are 31.5% and 6.8%.
     - It hits 1,790 questions Markov misses and misses 292 Markov hits.
     - The weight is chosen on hit rate, as everywhere in the study. MRR is best at higher weights (0.246 at 0.80 to 0.85, where hit@20 is still 0.341), so at 0.25 the hybrid finds more answers but ranks Markov's slightly lower.
   - **Predictions for the one test run, fixed before it** (the 20,000-sitting open test sample, seed 0, weight 0.25, Markov over all open training sittings; `scripts/score_open_hybrid.py --split test`). Validation sittings come from the training period and also chose the transformer's best epoch, so test scores are expected to be lower throughout (Markov over every song: 0.323 on validation, 0.287 on test).
     1. **The hybrid beats Markov over every song on hit@20:** the paired difference is above 0, with its 95% interval above 0. Expected size +0.008 to +0.030.
     2. **The hybrid beats today's 100,000-song blend on the open task** (0.199, step 6): hybrid hit@20 between 0.29 and 0.32, its interval clear of 0.199's.
     3. **Between 25% and 32% of the hybrid's hits fall outside the 100,000.** Validation gives 30.8% (28.6% to 32.9%). Validation's per-band hit rates applied to the test sample's answer mix (59.9% / 22.2% / 17.9%, step 6; validation's is 57.1% / 24.0% / 18.8%) give 28.3%, so the range is moved down.
     4. **On MRR the hybrid does not beat Markov:** the paired MRR difference's interval includes 0 or lies below it.
     5. **Beyond the 425,461 the hybrid stays within 0.01 of Markov's hit rate,** and among the top 100,000 it is above Markov.
   - **Test result: all five predictions held** (`reports/open_hybrid_test.json`; predictions committed in `8b55a1b` before the run). 20,000 sittings, 213,759 questions; Markov alone reproduces step 7's 0.2865 exactly.

     | System | Hit@20 | MRR@20 |
     |---|---|---|
     | **Hybrid, weight 0.25** | **0.307** (0.302 to 0.313) | 0.207 |
     | Markov over every song (step 7) | 0.287 (0.281 to 0.292) | 0.211 |
     | Transformer over 425,461 (step 8) | 0.250 (0.246 to 0.255) | 0.164 |
     | Today's 100,000-song blend (step 6) | 0.199 (0.195 to 0.204) | 0.128 |

     1. Held: hybrid − Markov on hit@20 is **+0.021** (+0.020 to +0.022), paired; predicted +0.008 to +0.030. The gap is the same as on validation even though both scores fell.
     2. Held: 0.307, inside 0.29 to 0.32, and +0.108 over today's blend (unpaired; step 6 kept summaries only).
     3. Held: 29.8% of its hits are outside the 100,000 (28.7% to 31.1%); predicted 25% to 32%. 9.8% are outside the 425,461.
     4. Held: MRR difference −0.004 (−0.005 to −0.003). The hybrid finds more answers but ranks Markov's hits a little lower.
     5. Held: beyond the 425,461, 0.198 against Markov's 0.200 (−0.003); among the top 100,000, 0.422 against 0.384. From 100,001 to 425,461: 0.324 against 0.301.
     - It hits 6,822 questions Markov misses and misses 1,033 that Markov hits.
     - **Against the ceilings** (step 6): 0.307 is 39% of the 0.797 a system over the 425,461 could reach, and 31% of 1.0 over every song. Today's blend reached 35% of its 0.563.
     - **What it means for step 10:** the hybrid is the best system on the open task on hit rate, and Markov over every song is slightly better on MRR. Step 10 chooses between them on validation, as planned.
10. **Choose and serve.** Pick the system for the service on validation, check that it ranks as its evaluation code did (as `check_serve.py` does), measure it (as `measure_api.py` does), and write it up in the README.
   - **Done.** The hybrid at weight 0.25 is chosen on validation: hit@20 0.344, against 0.323 for Markov over every song (paired +0.021). Markov is ahead on MRR (0.239 against 0.236), but the study chooses on hit rate. The open test result (0.307 against 0.287) agrees and played no part in the choice.
     - **The service** (`src/upnext/serve_open.py`, the API's default; `--service known` keeps the 100,000-song service). The blend, Markov and transformer are the three systems of the open task. The weight is read from `reports/open_hybrid_val.json`. History items resolve by `resolve.OpenResolver`:
       - a recording heard in training is used as itself;
       - otherwise a name matching such a song is replaced by it: the song a known spelling points to, else the most played song with that name;
       - an artist-only match or an unknown song is skipped, as step 3 chose.
     - The transformer reads a used song as itself if it has 5+ plays, else by its same-name known song, else not at all (`to_model.npy`). Names and play counts for responses come from DuckDB.
     - **Ranks as evaluated** (`scripts/check_serve_open.py`, `reports/serve_open_check.json`). 1,000 questions from the 20,000-sitting open test sample were each checked against the evaluation's own objects: the saved CPU parts through `open_hybrid.Candidates` for the blend and the transformer, and a separate `MarkovTable` for Markov. All three systems were identical in all 1,000, with no near-tie swaps. 102 of the questions had no song the transformer could read. The recording-id path through `recommend` matched in all 1,000.
     - **Measured** (`scripts/measure_api.py --service open`, `reports/api_timing_open.json`; laptop CPU, two threads, over HTTP):

       | Measure | Open service | 100,000-song service |
       |---|---|---|
       | Ready after launch | 7.7 s | 14.1 s |
       | Memory after start-up | 1.10 GB | 1.16 GB |
       | `/recommend`, blend, by id (median, 95th percentile) | 46 ms, 56 ms | about 12 ms, 20 ms |
       | `/recommend`, blend, as text | 61 ms, 77 ms; all 1,000 resolved | 27 ms, 35 ms |
       | `/songs` | 190 ms | 175 ms |
       | `/replay` | 105 ms | 48 ms |

       Start-up is faster because Markov is loaded from its table, not refit. Requests are slower because the transformer's output layer covers 4.3 times as many songs, and every request runs it, even for Markov, to show its probability. Memory stayed within the plan's 8 GB laptop.
     - **Demo.** It reads the running service from `/health`: the header shows the open-task hit rates (0.287 / 0.250 / 0.307) and the 25% weight, and the footer says every song can be recommended. Search no longer marks any song as not recommendable. Checked in the browser with a 97-play song, which now gets recommendations of other rare songs.
     - **Tests:** a synthetic open service covers the rules, the fallbacks (no song the transformer knows; a last song never followed), a song only Markov can name, the blend's candidates, the API and 100 requests from 8 threads (31 tests pass).

## Storage and memory

Measured or estimated on 11 December 2026. The laptop has 56 GB of free disk and 8 GB of memory; memory is the tighter limit.

| What | Disk | Notes |
|---|---|---|
| Listens already extracted | 6.7 GB | unchanged; everything is rebuilt from these |
| Open sittings and a 2.1-million-row vocabulary | about 150 MB | today's sittings take 30 MB |
| Name index for all songs (Part 1) | about 200 MB | 2.1 million ids plus about 3.8 million text spellings |
| Uncapped Markov table | about 100 MB | 7.9 million distinct song pairs in training (measured), stored as three integer columns |
| Transformer over 425,461 songs | about 440 MB a checkpoint | two song tables of about 220 MB; today's is 104 MB |
| Total new | about 1 to 1.5 GB | plus a second set of sittings, about 100 MB |

- **Nothing new goes to GitHub.** `data/processed` stays ignored, and GitHub refuses files over 100 MB anyway. Code, plans and small JSON reports are committed as now.
- **The Kaggle round trip grows a little.** The upload bundle holds both sets of sittings and the Markov table, about 350 MB. The trained model comes back as a download of about 440 MB.
- **Markov is saved, not refit, at this size.** The current service refits Markov in 10 seconds from Python dictionaries. With 7.9 million pairs across 2.1 million songs that would take far longer and use over a gigabyte of memory. Instead it is counted once in DuckDB and saved as a sorted table of (song, next song, count), which loads in seconds and looks up by binary search. This reverses step 2's choice in the API plan, for this size only; the API plan gets a note saying so when step 7 is done.
- **Memory on the laptop.** Serving needs the transformer (about 440 MB), the Markov table and the 2.1-million-song catalogue in 8 GB, alongside everything else running. That fits, as long as catalogue lookups use arrays rather than a Python dictionary of 2.1 million strings. Step 10 measures peak memory. Exact test scoring runs on the Kaggle GPU, not the laptop.
- **Old files.** The 11 GB of raw dumps in `data/raw` are only needed to re-extract. Nothing in this plan deletes them; that is your call.

## Decisions for you

- **Settled:** the hybrid (11 December). The transformer over all 2.1 million songs is out of scope unless the hybrid's results give a reason to revisit it.
- **What counts as a song in Part 2:** recording ids only (proposed), or also plays with only text. Text-only plays have no stable id, so they cannot be scored the same way, and matching them is Part 1's job.
- **A longer window.** More weeks of dumps would lift more songs over the 5-play threshold, which helps both parts of the hybrid. It means downloading and extracting many more dumps and rebuilding everything, so it is a plan of its own, after Part 2 shows how much coverage is worth.
- **GPU time for step 8:** one Kaggle run of about 7 to 8 hours, possibly split across two sessions.

## Risks

- **Name matching can join different songs.** Live and studio versions, remasters and covers share names. The resolution is always reported, and the match rate and collisions are measured in step 1.
- **A stand-in can mislead the models.** That is why step 3 measures it against dropping instead of assuming it helps.
- **The open-catalogue numbers are not comparable with the main tables:** different sittings, more questions, a larger answer space. They go in their own section.
- **The id alignment between the two vocabularies.** If the transformer's ids were not the first 425,461 open ids, the blend would mix up songs without any error. Step 5's check compares them song by song.
- **The Kaggle run may not fit in 12 hours.** The first epoch's time gives the projection, and the resume flag added in step 8 allows a second session. The sampled-loss fallback is described in step 8 but not planned.
- **Songs outside the transformer's vocabulary rank on Markov alone,** so they may rarely reach the top 20 next to songs that have both scores. Step 9 reports their share of hits; a low share is a result, not a bug.

## Out of scope

A transformer over all 2.1 million songs, audio or tag-based models for songs with no plays at all, personalisation by listener, and the longer window (above).
