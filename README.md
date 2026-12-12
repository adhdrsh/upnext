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
| GRU4Rec-style model | done; tuned GRU still loses to Markov by 0.030 |
| Markov + GRU blend | done; beats Markov by 0.014 |
| Markov + transformer blend | done; beats Markov by 0.024 to 0.025 on hit rate in each of three training seeds; best system so far |
| SASRec-style transformer | done; width 128 edges Markov on hit rate (+0.005 to +0.008 over three seeds), loses on MRR |
| Slice analysis (the project's own angle) | done for the GRU and the transformer (see below) |
| Confirmation on untouched test sittings | done; all seven headline and eight slice predictions fixed in advance held on 111,571 sittings no report had used |
| API and demo | done, local only (see below); ranks exactly as the evaluation code; about 5 ms a request |
| All songs: any song as input, recommendations beyond the 100,000 | in progress (`docs/all_songs_plan.md`): name index for all 2.1 million songs and the resolution rules done; a song's text finds the right known song 98.4% of the time. Part 1 done: the API and demo take any song (id or text), search all 2.1 million, and say what they did with each. Artist stand-ins lower every system (test, blend −0.012 hit@20, all 5 pre-registered predictions held), so artist-only songs are skipped. Part 2 (recommend beyond the 100,000): steps 5 and 6 done. On sittings that keep every song heard in training, 40% of answers are outside the 100,000, and today's systems score 0.187 to 0.199 hit@20 (best possible at 100,000 songs: 0.563; at 425,461: 0.797). Step 7: Markov counted over all songs and saved (34 MB, ranks exactly as `MarkovNext`) scores 0.287, the new bar for the hybrid. Step 8: the transformer over 425,461 songs (Kaggle, 7.5 h) scores 0.250 alone on the open task, up from 0.191 but below Markov's 0.287; it is ahead only on the most-played songs. Step 9: the hybrid blend (weight 0.25) scores **0.307** on the open task, +0.021 over Markov (paired) and +0.108 over today's blend; all five predictions held. Step 10: the hybrid is now what the API and demo serve, for any of the 2.1 million songs, ranking exactly as evaluated |

## First results on real data

Daily dumps of 22 November to 7 December 2026: 285 million plays from 51,330 users, most of them imported history from earlier years. The experiment uses the 15 days that the dumps cover fully.

| Setting | Value |
|---|---|
| Window | 22 Nov to 6 Dec 2026 (UTC), 24.9 million plays after removing exact duplicate rows |
| Plays with a song id | 18.7 million (75%); 17.6 million once plays repeated at the same user, time and song id are dropped, which is what the session builder does |
| Vocabulary | the 100,000 most-played songs in the training period |
| Sessions | 30-minute gap (checked against the real gaps, below), 2 to 50 plays; median length 5 |
| Train | sessions starting before 4 Dec: 573,188 sessions, 5.7 million plays, 43,437 users |
| Test | sessions starting 4 to 6 Dec: 131,571 sessions; scores use a random 20,000 of them |
| Repeats | kept, and counted as correct (settled below); 19% of test targets already appeared earlier in the same session |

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

### GRU, tuned on a GPU

Two further runs on a Kaggle GPU (`notebooks/train_gpu.ipynb`), both with exact softmax over all 100,000 songs instead of sampled negatives, up to 10 epochs with early stopping on validation hit rate. Same 20,000 test sittings.

| Model | Hit rate at 20 | 95% interval | MRR at 20 | GRU minus Markov, hit rate (paired interval) |
|---|---|---|---|---|
| Markov | 0.337 | 0.331 to 0.342 | 0.229 | |
| GRU, sampled softmax (above) | 0.264 | 0.259 to 0.269 | 0.187 | -0.073 (-0.076 to -0.070) |
| GRU, exact softmax, embedding 64, hidden 128 | 0.298 | 0.293 to 0.303 | 0.212 | -0.039 (-0.042 to -0.036) |
| GRU, exact softmax, embedding 128, hidden 256 | 0.307 | 0.302 to 0.312 | 0.212 | -0.030 (-0.032 to -0.027) |

- **Exact softmax helped most:** +0.034 hit rate at the same model size.
- **Doubling the model helped little:** +0.009 hit rate, nothing on MRR. It stopped early at epoch 7 (best at epoch 5) and overfits sooner.
- **More epochs would not help:** validation hit rate flattened at about 0.40 (smaller model) and 0.41 (larger) while training loss kept falling.

**Markov still beats the best GRU by 0.030**, and the interval excludes zero.

### Markov + GRU blend

Each candidate song is scored with `weight * P_markov + (1 - weight) * P_gru`, using the larger GRU. The weight was chosen on 5,000 validation sittings held out of GRU training (with a Markov table that had not seen them either): 0.6, though anything from 0.4 to 0.8 scores within 0.001 of it. Test sittings were not used to choose it.

| Model | Hit rate at 20 | 95% interval | MRR at 20 | 95% interval |
|---|---|---|---|---|
| GRU (larger) | 0.307 | 0.302 to 0.312 | 0.212 | 0.207 to 0.216 |
| Markov | 0.337 | 0.331 to 0.342 | 0.229 | 0.224 to 0.233 |
| Blend, weight 0.6 | 0.351 | 0.346 to 0.356 | 0.236 | 0.231 to 0.240 |

Blend minus Markov on hit rate: +0.014 (paired interval +0.013 to +0.016); on MRR: +0.007 (+0.006 to +0.008). **The blend is the best model so far, and the GRU adds something Markov lacks even though it loses alone.**

Why it works: over the 171,170 individual predictions in those sittings, both models were right on 34.2%, only Markov on 5.3%, only the GRU on 3.5%, and neither on 57.0%. The GRU's hits are not a subset of Markov's. The blend does not capture all of that: it loses 3,551 predictions that one of the models had right and gains 1,035 that neither had.

```bash
.venv/bin/python -m upnext.run_blend data/processed/sessions data/processed/models/gru_large.pt --max-val-sessions 5000
```

### Slice analysis: where each model works

The same 20,000 test sittings, 171,170 predictions, larger GRU, blend weight 0.6. Inside a slice each sitting gets one score (the share of its predictions in that slice that were right) and intervals resample sittings, as in the tables above. All numbers are hit rate at 20. Full results with intervals for every slice: `reports/slices.json`.

**1. Everything depends on whether the pair was seen before.**

| Did the answer ever follow the last song in training? | Predictions | GRU | Markov | Blend |
|---|---|---|---|---|
| Yes | 78,345 (46%) | 0.650 | 0.802 | 0.838 |
| No | 92,825 (54%) | 0.030 | 0.000 | 0.009 |

Markov wins the seen pairs by 0.151 (0.145 to 0.157). On unseen pairs Markov cannot score at all and the GRU gets 3%. **More than half of all predictions are ones where no model here does better than 3%**, and the blend keeps only a third of the GRU's small edge there (0.009 against 0.030). That is the largest room for improvement.

**2. The GRU is closest to Markov on popular songs and long sittings.**

| Slice | GRU | Markov | GRU minus Markov |
|---|---|---|---|
| Answer in the top 1,000 songs | 0.308 | 0.316 | -0.008 (-0.014 to -0.002) |
| Answer ranked 1,001 to 10,000 | 0.261 | 0.286 | -0.025 (-0.029 to -0.022) |
| Answer ranked below 10,000 | 0.254 | 0.290 | -0.037 (-0.040 to -0.034) |
| Sittings of 2 to 3 plays | 0.265 | 0.302 | -0.037 |
| Sittings of 25 to 50 plays | 0.441 | 0.448 | -0.007 |

**3. The blend gains more the more of the sitting it has seen.**

| Songs heard so far | Markov | Blend | Blend minus Markov |
|---|---|---|---|
| 1 | 0.352 | 0.359 | +0.007 (+0.005 to +0.009) |
| 2 to 4 | 0.345 | 0.361 | +0.016 (+0.014 to +0.017) |
| 5 to 9 | 0.373 | 0.392 | +0.019 (+0.017 to +0.021) |
| 10 or more | 0.378 | 0.400 | +0.022 (+0.020 to +0.025) |

This is what one would expect: Markov only looks at the last song, so the GRU's memory of the rest of the sitting matters more as the sitting goes on.

**4. Niche listeners are easier to predict, not harder.** Listeners are split into thirds by the share of their training plays that fall in the 10,000 most-played songs (cut points 32% and 50%; listeners with under 20 training plays set aside).

| Listener taste | Markov | Blend | GRU minus Markov |
|---|---|---|---|
| Niche third | 0.393 | 0.408 | -0.040 |
| Middle third | 0.293 | 0.304 | -0.031 |
| Mainstream third | 0.329 | 0.346 | -0.019 |

The GRU's deficit is largest for niche listeners, in line with finding 2. On the untouched test sittings (below) niche and middle listeners tie at -0.035, so read this as "smallest for mainstream listeners".

**5. What made no difference:** how much training history a listener has. Listeners with 1 to 9, 10 to 29 and 30 or more training sittings all score within 0.016 of each other, and the blend's gain is the same (+0.014 to +0.016) in each. None of these models uses the listener's identity, so this is expected. Listeners with no training history score lower (blend 0.307), on a small group (4,694 predictions).

The blend beats Markov in every slice examined; the gain ranges from +0.007 to +0.036.

**A follow-up that did not work: smarter blending.** Finding 1 suggested leaning on the GRU where Markov has little evidence. Four variants were tried on the 5,000 validation sittings (test sittings were not touched), against the plain blend's 0.3941:

| Variant | Best validation hit rate |
|---|---|
| Markov weight grows with how often the last song was followed in training | 0.3943 |
| Geometric instead of linear mix | 0.3943 |
| Reserve 1 to 5 of the 20 slots for the GRU's own picks | 0.3937 |
| Markov weight grows with how confident Markov is | 0.3941 |

None is better beyond noise. Every variant that recovers unseen-pair hits loses about as many seen-pair hits, because both compete for the same 20 slots. The premise was also wrong: Markov is almost never short of evidence. Only 416 of 43,919 validation predictions follow a song that was followed fewer than 10 times in training, since the vocabulary is the 100,000 most-played songs. The unseen pairs are a problem of the answer being unpredictable from the last song, not of thin counts, so a better blend rule will not fix them; a better model of the rest of the sitting might.

Not checked: time of day, because the data holds UTC timestamps without listener time zones. These are descriptions of where the scores differ, not tested explanations; "niche listeners play albums in order" is a guess that the data here has not confirmed.

```bash
.venv/bin/python -m upnext.run_slices data/processed/sessions data/processed/models/gru_large.pt
```

Limits of these numbers: the vocabulary cap and the song-id requirement keep only about 28% of plays in the window, so they describe popular, well-catalogued music; and the test period is three days.

Reproduce with:

```bash
.venv/bin/python -m upnext.sessions data/processed/listens data/processed/sessions --since 2026-11-22 --until 2026-12-07 --split-date 2026-12-04
.venv/bin/python -m upnext.run_baselines data/processed/sessions --k 20
```

### Transformer (SASRec-style)

`src/upnext/sasrec.py` is a causal transformer: song vector plus position vector, two attention layers, then one score per song. It reuses the GRU's training loop, loss, validation split and early stopping unchanged, so a difference in scores is a difference between the two networks. `scripts/check_sasrec.py` confirms that a position's scores do not change when later songs change.

Two widths were trained on a Kaggle GPU (`notebooks/train_gpu.ipynb`), width 256 once and width 128 with three seeds (below), with exact softmax, batch size 256 and up to 20 epochs with early stopping on validation hit rate. Same 20,000 test sittings.

| Model | Hit rate at 20 | 95% interval | MRR at 20 | Minus Markov, hit rate (paired interval) | Minus Markov, MRR (paired interval) |
|---|---|---|---|---|---|
| Markov | 0.337 | 0.331 to 0.342 | 0.229 | | |
| Transformer, width 128, 2 heads | 0.342 | 0.336 to 0.347 | 0.216 | +0.005 (+0.003 to +0.008) | -0.013 (-0.015 to -0.011) |
| Transformer, width 256, 4 heads | 0.336 | 0.330 to 0.341 | 0.209 | -0.001 (-0.003 to +0.002) | -0.019 (-0.021 to -0.017) |

- **Width 128 is the first sequence model here to pass Markov on hit rate at 20.** The margin is half a point and the paired interval excludes zero.
- **It still loses on MRR.** It puts the right song in the top 20 slightly more often than Markov but ranks it lower.
- **Wider was not better.** Width 256 stopped after 12 epochs (best at epoch 10, validation 0.444) with training loss 4.88 against validation loss 6.91. Width 128 ran 18 epochs (best at epoch 16, validation 0.449). Validation prefers width 128 too, so reporting it is not a test-set choice, though both were scored on test.
- **It is well ahead of the best GRU:** +0.035 on hit rate (paired interval +0.033 to +0.037), and 0.449 against 0.413 on validation.
- **Alone it is still below the Markov + GRU blend** (0.351): -0.009 (-0.012 to -0.007).

#### Retrained with two more seeds

The width-128 numbers above come from one training run (seed 0), and their intervals cover only which test sittings were drawn. Width 128 was retrained with seeds 1 and 2: `--seed` changes the starting weights, dropout and batch order, and keeps the same validation sittings, so early stopping and the blend's tuning set are the same as in the seed-0 run. Same 20,000 test sittings.

| Seed | Epochs (best) | Validation hit rate | Hit rate at 20 | MRR at 20 | Minus Markov, hit rate (paired interval) | Minus Markov, MRR (paired interval) |
|---|---|---|---|---|---|---|
| 0 | 18 (16) | 0.449 | 0.342 | 0.216 | +0.005 (+0.003 to +0.008) | -0.013 (-0.015 to -0.011) |
| 1 | 20 (20) | 0.452 | 0.345 | 0.217 | +0.008 (+0.006 to +0.010) | -0.011 (-0.013 to -0.010) |
| 2 | 17 (15) | 0.448 | 0.342 | 0.216 | +0.005 (+0.003 to +0.007) | -0.013 (-0.014 to -0.011) |

- **The result holds.** Every seed beats Markov on hit rate with a paired interval above zero, and every seed loses to it on MRR. Test hit rate spans 0.3416 to 0.3448 across seeds.
- **Seed-to-seed spread is small next to the gaps it is meant to check.** It is 0.003 on hit rate, against the +0.005 to +0.008 lead over Markov and the 0.006 gap down to width 256 (0.336, one seed). Width 256 is below all three width-128 seeds.
- **Seed 1 did not stop early.** It ran into the 20-epoch cap with validation still rising (0.4507 to 0.4516 over the last epoch), so its slightly higher score may partly come from training to the end of the budget rather than from the seed.

Three seeds show the size of the spread; they are too few to put an interval on it.

Reports: `reports/sasrec_128.json`, `reports/sasrec_256.json`, `reports/sasrec_128_s1.json`, `reports/sasrec_128_s2.json`. Everything below uses width 128, seed 0, unless it says otherwise.

#### Markov + transformer blend

The same blend as before with the transformer in the GRU's place. The weight on Markov was tuned on the same 5,000 validation sittings and came out at 0.3 (it was 0.6 with the GRU), so the blend now leans on the transformer.

| Model | Hit rate at 20 | 95% interval | MRR at 20 |
|---|---|---|---|
| Markov | 0.337 | 0.331 to 0.342 | 0.229 |
| Transformer | 0.342 | 0.336 to 0.347 | 0.215 |
| Markov + GRU blend | 0.351 | 0.346 to 0.356 | 0.236 |
| Markov + transformer blend | 0.361 | 0.356 to 0.366 | 0.227 |

- **Best hit rate in the project:** +0.025 over Markov (+0.023 to +0.026), +0.020 over the transformer alone (+0.017 to +0.021), and +0.010 over the Markov + GRU blend (+0.009 to +0.012). All are paired intervals on the same sittings.
- **Not the best MRR.** It is 0.0015 below Markov (-0.0029 to -0.0002) and below the Markov + GRU blend (0.236). The weight was tuned for hit rate at 20, and a blend that leans on the transformer inherits its weaker ordering near the top of the list. With other training seeds the sign against Markov changes (below).
- **Per question** (171,170): both right 35.9%, only Markov 3.6%, only the transformer 5.0%, both wrong 55.4%. The blend got 627 right that both models missed and lost 3,903 that at least one had.

Blending each retrained seed the same way (`reports/blend_sasrec_s1.json`, `reports/blend_sasrec_s2.json`):

| Seed | Weight on Markov | Blend hit rate at 20 | Blend MRR at 20 | Minus Markov, hit rate (paired interval) | Minus Markov, MRR (paired interval) |
|---|---|---|---|---|---|
| 0 | 0.3 | 0.361 | 0.227 | +0.025 (+0.023 to +0.026) | -0.0015 (-0.0029 to -0.0002) |
| 1 | 0.4 | 0.361 | 0.231 | +0.024 (+0.023 to +0.026) | +0.0020 (+0.0008 to +0.0033) |
| 2 | 0.2 | 0.361 | 0.226 | +0.024 (+0.022 to +0.026) | -0.0028 (-0.0042 to -0.0014) |

- **The hit-rate gain is stable:** 0.3606 to 0.3615 across seeds, all ahead of Markov by about 0.024, and all above the Markov + GRU blend (0.351; the paired comparison with it was run for seed 0 only).
- **The MRR verdict against Markov is not stable.** Its sign follows the tuned weight: the more weight on Markov, the better the MRR. The weight itself is poorly pinned down, because validation hit rate is nearly flat between 0.2 and 0.4 (it moves by at most 0.0011 for any seed). So the blend's MRR is roughly level with Markov's, within 0.003 either way, rather than reliably below it. It stays below the Markov + GRU blend (0.236) for every seed.

Scored on the laptop, the transformer alone gives 0.3419 and MRR 0.2147, against 0.3419 and 0.2155 in the GPU run; the difference is in the fourth decimal and comes from the two machines' arithmetic.

#### Where the transformer differs from Markov

Hit rate at 20 by slice (`reports/slices_sasrec.json`), with the transformer-minus-Markov paired interval.

| Slice | Questions | Transformer | Markov | Blend | Transformer minus Markov |
|---|---|---|---|---|---|
| Pair seen in training | 78,345 | 0.729 | 0.802 | 0.840 | -0.072 (-0.078 to -0.067) |
| Pair never seen | 92,825 | 0.058 | 0.000 | 0.033 | +0.057 (+0.055 to +0.060) |
| 1 song heard so far | 20,000 | 0.342 | 0.352 | 0.366 | -0.011 (-0.014 to -0.007) |
| 2 to 4 | 40,628 | 0.356 | 0.345 | 0.373 | +0.011 (+0.008 to +0.014) |
| 5 to 9 | 37,990 | 0.389 | 0.373 | 0.405 | +0.017 (+0.012 to +0.021) |
| 10 or more | 72,552 | 0.399 | 0.378 | 0.414 | +0.021 (+0.016 to +0.025) |
| Answer in the top 1,000 songs | 34,922 | 0.336 | 0.316 | 0.346 | +0.020 (+0.014 to +0.027) |
| Answer ranked 1,001 to 10,000 | 50,510 | 0.298 | 0.286 | 0.312 | +0.012 (+0.008 to +0.016) |
| Answer ranked below 10,000 | 85,738 | 0.287 | 0.290 | 0.311 | -0.003 (-0.006 to -0.0004) |

- **Unseen pairs are no longer a dead zone.** The transformer scores 0.058 where Markov scores zero and the GRU scored 0.030. It is still low: most of what was unpredictable stays unpredictable.
- **Markov keeps its lead on seen pairs** (0.802 against 0.729), which is where the lookup table is hard to beat. The GRU was at 0.650 there.
- **The transformer's lead grows with history.** It trails Markov after one song, where it has nothing more to go on than Markov does, and leads by 0.021 after ten or more.
- **Its lead over the GRU does not grow with history.** Transformer minus GRU is +0.034 after one song, +0.037 after 2 to 4, +0.037 after 5 to 9 and +0.035 after ten or more (paired, from the two per-question tables). The gain is already there when there is only one song to look at, so reaching earlier songs directly does not explain why the transformer beats the GRU.
- **The blend beats Markov in every slice,** by +0.014 to +0.055.

The table and bullets above use the seed-0 transformer. Seeds 1 and 2 were sliced the same way, each with its own blend weight (`reports/slices_sasrec_s1.json`, `reports/slices_sasrec_s2.json`):

| Finding | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Transformer on unseen pairs | 0.058 | 0.057 | 0.055 |
| Transformer minus Markov, pair seen | -0.072 | -0.062 | -0.071 |
| Transformer minus Markov, 1 song heard | -0.011 | -0.008 | -0.011 |
| Transformer minus Markov, 10 or more | +0.021 | +0.024 | +0.021 |
| Transformer minus Markov, answer ranked below 10,000 | -0.003 (-0.006 to -0.0004) | +0.000 (-0.003 to +0.003) | -0.002 (-0.005 to +0.000) |
| Transformer minus GRU, 1 song / 10 or more | +0.034 / +0.035 | +0.036 / +0.038 | +0.033 / +0.036 |
| Blend minus Markov, smallest to largest slice gap | +0.014 to +0.055 | +0.013 to +0.053 | +0.011 to +0.051 |

- **Every finding in the bullets holds in all three seeds.** In each one the transformer trails Markov after one song and on seen pairs, leads after ten or more songs, and scores 0.055 to 0.058 on unseen pairs. Its lead over the GRU is flat across history. The blend beats Markov in every slice, with every paired interval above zero.
- **One small result does not hold.** Seed 0 trailed Markov on the rarest answers (ranked below 10,000) by 0.003 with an interval just below zero. Seeds 1 and 2 put that gap at +0.000 and -0.002, with intervals that include zero. Read it as level with Markov. On the untouched sittings (below) it is -0.002, +0.001 and -0.002, with seeds 0 and 2 now clearly below zero: slightly behind Markov, by about 0.002.
- The transformer-minus-GRU comparison reuses the one GRU run, so it varies only the transformer's seed.

These are descriptions of where the scores differ, not tested explanations.

```bash
.venv/bin/python -m upnext.run_blend data/processed/sessions data/processed/models/sasrec_128.pt --max-val-sessions 5000 --out reports/blend_sasrec.json
.venv/bin/python -m upnext.run_slices data/processed/sessions data/processed/models/sasrec_128.pt --blend-report reports/blend_sasrec.json --cache data/processed/questions_sasrec.parquet --out reports/slices_sasrec.json
.venv/bin/python -m upnext.run_slices data/processed/sessions data/processed/models/sasrec_128_s1.pt --blend-report reports/blend_sasrec_s1.json --cache data/processed/questions_sasrec_s1.parquet --out reports/slices_sasrec_s1.json
```

## Confirmation on untouched test sittings

Every test number above comes from the same random 20,000 of the 131,571 test sittings, and choices were made while those numbers were visible. As a check, the finished systems were scored once on the other 111,571 sittings (975,213 predictions), which nothing had scored before. The plan, with seven predictions, was committed before any of them was scored (`docs/fresh_test_plan.md`, commit `d69020f`), and so was the scorer (`9d15da0`). Models and blend weights were frozen: the saved files and the weights from the existing blend reports, with nothing retrained or retuned. Same three test days and same listeners, so this checks reuse of the 20,000 sample, not a new period.

**All seven predictions held**, 18 checks in all. Each passes if its paired 95% interval is on the predicted side of zero.

| # | Prediction | Untouched sittings (paired interval) | Used 20,000 |
|---|---|---|---|
| P1 | Transformer beats Markov on hit rate, seeds 0 / 1 / 2 | +0.0058 (+0.0048 to +0.0068) / +0.0082 (+0.0072 to +0.0092) / +0.0060 (+0.0050 to +0.0070) | +0.005 / +0.008 / +0.005 |
| P2 | Transformer behind Markov on MRR | -0.0136 / -0.0117 / -0.0130, every interval below zero | -0.013 / -0.011 / -0.013 |
| P3 | GRU behind Markov on hit rate | -0.0295 (-0.0305 to -0.0285) | -0.030 |
| P4 | Markov + GRU blend beats Markov, hit rate and MRR | +0.0137 (+0.0132 to +0.0143) and +0.0078 (+0.0074 to +0.0082) | +0.014 and +0.007 |
| P5 | Markov + transformer blend beats Markov on hit rate | +0.0240 / +0.0235 / +0.0244, every interval above +0.022 | +0.025 / +0.024 / +0.024 |
| P6 | Markov + transformer blend beats the Markov + GRU blend on hit rate | +0.0103 / +0.0098 / +0.0107, every interval above +0.009 | +0.010 / +0.010 / +0.009 |
| P7 | Width 256 below width 128 on hit rate, against each seed | -0.0063 / -0.0087 / -0.0065, every interval below zero | -0.006 / -0.009 / -0.006 |

Scores on the untouched sittings:

| Model | Hit rate at 20 | 95% interval | MRR at 20 |
|---|---|---|---|
| Popularity | 0.019 | 0.018 to 0.020 | 0.006 |
| Markov | 0.333 | 0.331 to 0.336 | 0.226 |
| GRU (larger) | 0.304 | 0.302 to 0.306 | 0.209 |
| Transformer, width 128, seeds 0 / 1 / 2 | 0.339 / 0.342 / 0.339 | 0.337 to 0.344 over the three | 0.213 / 0.215 / 0.213 |
| Transformer, width 256 | 0.333 | 0.331 to 0.335 | 0.208 |
| Markov + GRU blend | 0.347 | 0.345 to 0.350 | 0.234 |
| Markov + transformer blend, seeds 0 / 1 / 2 | 0.357 / 0.357 / 0.358 | 0.355 to 0.360 over the three | 0.225 / 0.228 / 0.223 |

- **The fragile claim held.** The transformer's lead over Markov, half a point on the used sample, is +0.006 to +0.008 here, with paired intervals of about ±0.001.
- **The gaps between systems barely moved.** Across the 18 predicted gaps the largest change from the used sample is 0.0012 (seed 2's blend over the GRU blend, +0.0094 to +0.0107); most moved by 0.0008 or less.
- **Every system scores slightly lower,** by 0.0026 to 0.0041 on hit rate (popularity by 0.0005). All stay inside their intervals from the used sample. Because the drop is shared, it says these sittings are a little harder overall, not that the used sample favoured any model.
- **The blend's MRR against Markov, which had no prediction,** came out -0.0012, +0.0018 and -0.0029 for seeds 0, 1 and 2: the same pattern as before, so "roughly level" stands.

Report: `reports/fresh_test.json`; per-sitting scores in `data/processed/fresh_scores.parquet`. Scoring took 58 minutes on the laptop with two CPU threads.

```bash
.venv/bin/python -m upnext.run_fresh data/processed/sessions --threads 2
```

### Slices on the untouched sittings

The slice analysis was then run on the same 111,571 sittings, for the larger GRU and for each of the three transformer seeds, with their blends. Eight slice predictions were committed first (addendum to `docs/fresh_test_plan.md`, commit `7bf6126`). The slice runs reproduce the overall scores in `reports/fresh_test.json` exactly (to 3e-15), though they are computed by different code.

**All eight held**, 21 checks in all. Transformer predictions had to hold for each seed separately.

| # | Prediction | Untouched sittings, seeds 0 / 1 / 2 | Used 20,000 |
|---|---|---|---|
| S1 | Transformer beats Markov on unseen pairs | +0.057 / +0.057 / +0.058 | +0.055 to +0.057 |
| S2 | Transformer behind Markov on seen pairs | -0.072 / -0.064 / -0.073 | -0.062 to -0.072 |
| S3 | Transformer behind Markov after 1 song | -0.009 / -0.007 / -0.009 | -0.008 to -0.011 |
| S4 | Transformer beats Markov after 10 or more songs | +0.018 / +0.021 / +0.017 | +0.021 to +0.024 |
| S5 | Transformer blend beats Markov in all 25 slice labels | smallest gap +0.012 / +0.013 / +0.012 | +0.011 |
| S6 | GRU blend beats Markov in all 25 slice labels | smallest gap +0.006 | +0.007 |
| S7 | GRU behind Markov on seen pairs, ahead on unseen pairs | -0.153; +0.031 | -0.151; +0.030 |
| S8 | Transformer beats the GRU in every songs-heard band, lead varies by less than 0.01 | +0.032 to +0.039 in every band; range 0.004 / 0.004 / 0.005 | range at most 0.006 |

- **The lead after ten or more songs is a little smaller** (+0.017 to +0.021, against +0.021 to +0.024). The pattern holds, behind after one song and ahead after ten, but the used sample flattered its size slightly.
- **The rarest answers, which had no prediction:** transformer minus Markov is -0.0018 (-0.0029 to -0.0006), +0.0008 (-0.0003 to +0.0019) and -0.0022 (-0.0033 to -0.0011). Slightly behind Markov in two of three seeds, as the used sample hinted, not level.
- **No other slice changed sign.** Across all 25 labels and all four models, every gap that was clearly positive or negative on the used sample is on the same side here. A few gaps that were level before are now clear of zero, all in the direction the used sample pointed: the transformer leads Markov for niche listeners by 0.005 to 0.007 in every seed, and trails it on sittings of 2 to 3 plays in seeds 0 and 2.
- **One description needs a correction.** The GRU's deficit to Markov is -0.035 for both niche and middle listeners, not largest for niche (-0.040 against -0.031 on the used sample). Niche listeners are still the easiest to predict (Markov 0.383, against 0.296 and 0.332).

Reports: `reports/slices_fresh_gru.json`, `reports/slices_fresh_sasrec.json`, `_s1`, `_s2`; checks in `reports/fresh_slices_check.json`. The four runs took about an hour on the laptop.

```bash
.venv/bin/python -m upnext.run_slices data/processed/sessions data/processed/models/sasrec_128.pt --fresh --blend-report reports/blend_sasrec.json --cache data/processed/questions_fresh_sasrec.parquet --out reports/slices_fresh_sasrec.json
.venv/bin/python scripts/check_fresh_slices.py
```

## API and demo

A small local service puts the study's frozen systems behind an HTTP API and a one-page demo. It is a showcase, not a product: nothing was retrained or retuned, and no reported number depends on it. Plan and step-by-step record: `docs/api_demo_plan.md`.

**What it serves.** Three systems, each ranked exactly as the evaluation ranked it: Markov (`MarkovNext`, the baseline in every table), the width-128 transformer (seed 0), and their blend with the tuned weight of 0.3 on Markov, read from `reports/blend_sasrec.json`. Markov is refit on the training sittings at start-up. The GRU is left out; its blend still has the best MRR measured, so this is a choice for the demo, not a ranking of systems. Song names come from `src/upnext/catalogue.py`, which names each of the 100,000 recordings by the spelling most often submitted with it in the training period, and checks its play counts against `vocab.parquet`.

| Endpoint | What it does |
|---|---|
| `GET /` | the demo page |
| `GET /songs?q=` | find songs by track or artist among all 2,126,029 heard in training, most played first, each marked whether it can be recommended |
| `POST /recommend` | `{"history": [...], "k": 20, "system": "blend"}`, where each item is a recording id or `{"track": ..., "artist": ...}`: the top k, named, with the Markov and transformer probabilities and whether each song ever followed the last one in training, plus what was done with each history item |
| `GET /replay?sitting=` | step through a test sitting and show where each system ranked the song that came next |
| `GET /health`, `/docs` | what is loaded; interactive API docs |

**Any song as input** (all-songs plan, steps 1 to 4). Each history item is resolved, and the response says how:
- **known:** one of the 100,000 recordings. It is used.
- **same name:** another recording id, or text, whose name matches a known song. That song is used.
- **artist only:** the artist has known songs, but this song is not one of them. It is skipped. Standing in one of the artist's songs was measured and made every system worse (test, blend −0.012 hit@20, `reports/standin_test.json`).
- **unknown:** skipped.

Only the last 50 used songs count, the longest sitting the models saw. An empty or fully skipped history gets the most played songs, and the response says so.

**Every song as output: the open service** (all-songs plan step 10; now the default, `src/upnext/serve_open.py`). It recommends any of the 2,126,029 songs heard in training. The blend is the hybrid of step 9: weight 0.25 × Markov over every song + 0.75 × the transformer over the 425,461 songs with 5+ plays. It was chosen on validation (hit@20 0.344 against 0.323 for Markov over every song) and scored 0.307 against 0.287 on the open test sample. Markov is Markov over every song; the transformer is the 425,461-song model alone. A history item heard in training is used as itself; a name matching such a song is replaced by it; anything else is skipped. `--service known` runs the 100,000-song service described below.
- **It ranks as the evaluation did, exactly.** For 1,000 open test questions, all three systems returned the same top 20 in the same order as the evaluation code, with no near-tie swaps; 102 of them had no song the transformer could read. The full path from recording ids to named results matched too (`scripts/check_serve_open.py`, `reports/serve_open_check.json`).
- **Speed and size** (`scripts/measure_api.py --service open`, `reports/api_timing_open.json`): ready in 7.7 s, 1.10 GB after start-up. `/recommend` takes a median 46 ms (95th percentile 56 ms) for the blend, and 61 ms with the history as text, all 1,000 fully resolved. `/songs` takes 190 ms, `/replay` 105 ms. The model's output layer is 4.3 times larger than at 100,000 songs, so a request costs about 4 times as long; Markov is no longer refit at start-up but loaded, so start-up is faster.
- Songs are named and counted from the name index in DuckDB, so the 2.1 million names never become Python strings.

**Does the 100,000-song service rank as the evaluation did?** Yes, exactly. For 1,000 test prefixes, all three systems returned the same top 20 in the same order as the evaluation code. So did the full path from recording ids to named results, with the name index loaded and every id resolved as known (`scripts/check_serve.py`, `reports/serve_check.json`). The check allowed swaps of near-tied songs, because the evaluation scored whole sittings in one pass and the service sees one prefix at a time, but none occurred. Unit tests cover every endpoint on synthetic data.

**Speed and size,** measured from outside on the laptop CPU with two threads (`scripts/measure_api.py`, `reports/api_timing.json`):

| Measure | Result |
|---|---|
| Ready after launch | 14.1 s (12.9 s loading the model, the name index and fitting Markov) |
| Memory | 1.16 GB after start-up, 1.55 GB after the requests |
| `/recommend`, each system, 1,000 prefixes as recording ids | median about 12 ms, 95th percentile about 20 ms |
| `/recommend`, the same prefixes as track and artist text | median 27 ms, 95th percentile 35 ms; all 1,000 fully resolved |
| `/songs`, 200 searches over 2.1 million songs | median 175 ms, 95th percentile 197 ms |
| `/replay`, sittings of 5 to 15 songs | median 48 ms, 95th percentile 90 ms |

Resolving the history through the name index adds about 7 ms per request; it was about 5 ms in total before.

The three systems cost the same because every request runs the transformer once, even for Markov, to show its probability next to each song.

**The demo.** *Build a sitting* lists the three systems side by side and tags each song as a seen pair (Markov's ground), a new pair (only the transformer can offer it) or a replay. *Replay a test sitting* shows, step by step, where each system ranked the real next song. The measured hit rates on the untouched sittings are shown above any list, because one list says nothing about them.

![Build a sitting](docs/img/demo_build.jpg)

![Replay a test sitting](docs/img/demo_replay.jpg)

![A sitting with songs outside the 100,000](docs/img/demo_any_song.jpg)

In the first screenshot the sitting is "No Surprises" by Radiohead, then "One More Time" by ALPHA DRIVE ONE. Markov fills its list with ALPHA DRIVE ONE songs that followed that song in training, while the transformer offers Radiohead songs that never did. It is one example, not evidence, but it is the seen and unseen pair finding in a form anyone can see. In the third, "Wild Flower" by The Cult and "Top Shelf" by Warmduscher are heard in training but are not among the 100,000. Both artists have known songs, so both are marked "skipped: only the artist is known", and the lists follow "Creep" alone.

**Limits.**
- Local only: it listens on 127.0.0.1, with no accounts and no hosting.
- It needs the ignored data and model files, so it does not run from a fresh clone.
- Song names are a guess at the usual spelling; 3,148 recordings share their name with another, so search shows play counts and part of the recording id.
- Replays count as correct, as in the study, so a song often comes back as its own top pick.
- The open service recommends any song heard in training, but not songs first heard after 3 December (9.5% of test-period plays with a recording id), and songs heard fewer than 5 times rank on Markov alone. With `--service known`, only the 100,000 most played can be recommended.
- Search matches the track or the artist, not both at once ("creep radiohead" finds nothing). Plays submitted without a recording id cannot be searched, though their text can be given as input.

```bash
.venv/bin/pip install -e ".[models,serve]"
.venv/bin/python -m upnext.catalogue data/processed/listens data/processed/sessions --since 2026-11-22
.venv/bin/python -m upnext.names data/processed/listens data/processed/sessions --since 2026-11-22
.venv/bin/python -m upnext.api --port 8000    # then open http://localhost:8000 (the open service)
.venv/bin/python scripts/check_serve_open.py
.venv/bin/python scripts/measure_api.py --service open
.venv/bin/python -m upnext.api --service known --port 8000    # the 100,000-song service
.venv/bin/python scripts/check_serve.py
.venv/bin/python scripts/measure_api.py
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

For the models and the API add the extras: `.venv/bin/pip install -e ".[dev,models,serve]"`.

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
| `src/upnext/gru.py`, `run_gru.py` | the GRU model; trains and scores it |
| `src/upnext/sasrec.py`, `run_sasrec.py` | the transformer; shares the GRU's training loop |
| `src/upnext/blend.py`, `run_blend.py` | Markov + GRU blend; picks the weight and scores it |
| `src/upnext/slices.py`, `run_slices.py` | per-prediction results and the slice comparison |
| `src/upnext/catalogue.py` | song names for the vocabulary, for the API and demo |
| `src/upnext/names.py` | a name index for all 2.1 million songs heard in training: text keys and artists, for looking up any song |
| `src/upnext/resolve.py` | resolves any song (id or text) to a known song, a same-name match, an artist stand-in or unknown |
| `src/upnext/context.py` | the same sittings with unknown songs kept in place, checked against `train.parquet` / `test.parquet` |
| `src/upnext/standin.py` | scores dropping unknown songs against same-name matches and artist stand-ins |
| `src/upnext/open_task.py` | the open task: answers among all 2.1 million songs, its ceilings, and today's systems scored on it |
| `src/upnext/markov_table.py` | Markov over every song, counted once in DuckDB and saved; ranks exactly as `MarkovNext` |
| `src/upnext/open_hybrid.py` | inputs for the 425,461-song transformer run, and its part of the hybrid blend on the open task |
| `scripts/score_open_hybrid.py` | the hybrid blend on the open task: tune the weight on validation, score the test sample once |
| `notebooks/train_open_gpu.ipynb` | the 425,461-song transformer on a Kaggle GPU (bundle: `scripts/make_open_bundle.sh`) |
| `src/upnext/serve.py` | the frozen models answering one history at a time; checked by `scripts/check_serve.py` |
| `src/upnext/serve_open.py` | the open service: the hybrid over every song heard in training; checked by `scripts/check_serve_open.py` |
| `src/upnext/api.py` | HTTP API: `/health`, `/songs`, `/recommend`, `/replay`; `python -m upnext.api` |
| `src/upnext/static/demo.html` | the demo page, served at `/` |
| `notebooks/train_gpu.ipynb` | GRU training on a Kaggle GPU |
| `src/upnext/synth.py` | fake listens in the real format |

## Decisions settled

Settled on 12 December 2026, after every prediction had been scored, so none of them changes a reported number. Each stays as the study already ran it; the evidence is why.

- **Repeats: replays count as correct.** A replay is a real next play, and a service should be able to offer one, so the evaluation keeps them. Every prediction was fixed and scored with them in. Of the test answers, 19.2% replay a song from earlier in the same sitting, and 8.7% replay the song just before (the plays `--collapse-repeats` would remove). The replay-free view is the "answer already played this sitting: no" slice, on the 111,571 untouched sittings (`reports/slices_fresh_*.json`):

  | Answers new to the sitting (787,926) | Hit@20 | Minus Markov (paired) |
  |---|---|---|
  | Markov | 0.280 | |
  | GRU, tuned | 0.261 | −0.019 (−0.020 to −0.018) |
  | Transformer, 3 seeds | 0.291 to 0.294 | **+0.011 to +0.014**, every interval above zero |
  | Markov + transformer blend, 3 seeds | 0.302 to 0.303 | +0.022 to +0.023 |

  - **Without replays every verdict holds, and the transformer's lead roughly doubles** (about +0.006 overall on these sittings). Replays favour Markov: on them the transformer trails by 0.013 and the GRU by 0.097.
  - So counting replays understates the transformer's lead, not the reverse.
  - `--collapse-repeats` stays available but unused; it would need every model retrained.

- **Session gap: 30 minutes.** The gaps between one user's consecutive plays, over the study's window, with the plays the session builder uses (17.6 million gaps; `scripts/measure_session_gaps.py`, `reports/session_gaps.json`):
  - **Most gaps are one song long.** The median is 3.6 minutes, half fall between 2.5 and 5.2, and 90% are under 12.9 minutes; 3 to 4 minutes alone holds 24%.
  - **The curve falls steeply until about 20 minutes and then flattens into a long tail.** As a share of gaps per minute of gap length: 24% at 3 to 4 minutes, 0.57% at 10 to 15, 0.13% at 20 to 25, 0.09% at 25 to 30, 0.06% at 30 to 40 and 0.03% at 50 to 60. There is no dip to cut at, so any threshold in the flat part is a convention; 30 minutes is a common one in session-based work and sits well inside the flat part.
  - **It decides few gaps.** 93.1% of gaps are under 30 minutes and only 3.7% lie between 15 and 60. Moving the cut changes the number of sittings more: 15 minutes would make 33% more cuts and 60 minutes 20% fewer.
  - **Not tested:** the results were not rerun at another threshold, which would need new sittings and retrained models. This is a limitation, not a finding.

- **Slices for the write-up: seen versus unseen pairs, then songs heard so far.** Both were predicted before the untouched sittings were scored and both held there, in all three seeds (111,571 sittings; ranges are across seeds):

  | Slice | Questions | Transformer minus Markov | GRU minus Markov | Blend minus Markov |
  |---|---|---|---|---|
  | Pair never seen in training | 531,083 | **+0.057 to +0.058** (Markov scores 0) | +0.030 | +0.028 to +0.039 |
  | Pair seen in training | 444,130 | **−0.073 to −0.064** | −0.153 | +0.023 to +0.042 |
  | 1 song heard so far | 111,571 | −0.009 to −0.007 | −0.043 | +0.012 to +0.013 |
  | 2 to 4 | 227,123 | +0.010 to +0.013 | −0.027 | +0.027 to +0.028 |
  | 5 to 9 | 214,158 | +0.016 to +0.018 | −0.020 | +0.032 to +0.033 |
  | 10 or more | 422,361 | **+0.017 to +0.021** | −0.015 | +0.032 to +0.034 |

  - **The pair split is the largest effect in the study, and it reverses sign.** It is also why the blend wins: Markov owns the seen pairs and the transformer is the only system that scores on unseen ones.
  - **History length shows the transformer gaining as it hears more,** from slightly behind Markov after one song to clearly ahead after ten.
  - **The other slices go to an appendix:** answer popularity, listener taste, sitting length (which largely repeats history length), whether the listener played the answer in training, the listener's number of training sittings, and replays (above). Their transformer-minus-Markov gaps are smaller (at most 0.025), and two are level with Markov: answers ranked below 10,000 (−0.002 to +0.001) and the middle third of listener taste (+0.000 to +0.003).
