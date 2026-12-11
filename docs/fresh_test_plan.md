# Plan: one confirmation run on untouched test sittings

Status: **run once on 11 December 2026. All seven predictions held** (18 checks). Results are in the README section "Confirmation on untouched test sittings" and in `reports/fresh_test.json`.

The slice addendum at the end was run the same day, after its own commit (`7bf6126`). **All eight slice predictions held** (21 checks). Results are in the same README section, in `reports/slices_fresh_*.json` and in `reports/fresh_slices_check.json` (`scripts/check_fresh_slices.py`).

This plan was committed (`d69020f`) before any untouched sitting was scored, and the scorer (`9d15da0`) before the full run. Apart from these status notes, the text below is unchanged from that commit, so the predictions are as they were fixed in advance.

## Why

Every test number in the README comes from the same random 20,000 of the 131,571 test sittings (`sample_sessions`, seed 0). Choices were made while those numbers were visible: reporting width 128 rather than 256, using the plain blend, the slices to report, and how to read each result. Validation agreed with each choice, so the risk is modest, but the test intervals cannot rule out that the 20,000 were looked at too often. The other 111,571 test sittings have never been scored by anything. Scoring the finished systems on them once, with nothing changed, checks whether the results depend on that one sample.

Retraining more seeds cannot do this. Seeds measure training luck; this measures sample reuse.

## What it is and is not

- **Same three days, same listeners.** The untouched sittings come from 4 to 6 December, like the used ones. This tests reuse of the 20,000 sample. It does not test a new time period or new listeners. That needs data from after 6 December (see "Later" below).
- **Disjoint by construction.** The fresh set is every test sitting not in the seed-0 sample of 20,000: 111,571 sittings, 975,213 predictions.
- **Bigger than the original sample.** With about 5.6 times as many sittings, intervals should be roughly 2.4 times narrower.

## Frozen before the run

Nothing below may change after the first untouched sitting is scored.

- **Models:** the saved files in `data/processed/models/` as they are (`gru_large.pt`, `sasrec_128.pt`, `sasrec_128_s1.pt`, `sasrec_128_s2.pt`, `sasrec_256.pt`). No retraining.
- **Blend weights:** taken from the existing reports, not retuned. Markov + GRU 0.6 (`blend.json`); Markov + transformer 0.3 for seed 0 (`blend_sasrec.json`), 0.4 for seed 1, 0.2 for seed 2.
- **Baselines:** Markov and popularity fitted on the same training sittings as before.
- **Metrics:** hit rate and MRR at 20, one score per sitting, bootstrap over sittings (1,000 resamples, seed 0), paired intervals for differences. This is the same as every other report.
- **Code:** scoring goes through the existing `Blend`, `MarkovNext`, `Popularity` and `recommend_all` paths. The only new code chooses the sittings and collects the results.

## Predictions

Each prediction passes if its 95% paired interval lies entirely on the predicted side of zero. All are written down here, so a failure gets reported, not dropped.

| # | Prediction | Basis on the used 20,000 |
|---|---|---|
| P1 | Transformer width 128 beats Markov on hit rate, separately for seeds 0, 1 and 2 | +0.0053, +0.0081, +0.0050 |
| P2 | Transformer width 128 is behind Markov on MRR, for each seed | -0.0131, -0.0114, -0.0128 |
| P3 | Tuned GRU is behind Markov on hit rate | -0.030 |
| P4 | Markov + GRU blend beats Markov on hit rate and on MRR | +0.014, +0.007 |
| P5 | Markov + transformer blend beats Markov on hit rate, for each seed | +0.024 to +0.025 |
| P6 | Markov + transformer blend beats Markov + GRU blend on hit rate, for each seed | +0.010 (seed 0) |
| P7 | Width 256 is below width 128 on hit rate, against each of the three seeds | 0.336 against 0.342 to 0.345 |

No prediction is made for the Markov + transformer blend's MRR against Markov. Across seeds it was -0.0015, +0.0020 and -0.0028, so its sign is already known to follow the weight. The fresh estimate is reported as it comes out.

**Second check, on size.** For each system, note whether its fresh hit rate falls inside its 95% interval from the used 20,000. If several systems fall outside in the same direction, the used sample was unrepresentative, even if every prediction passes.

**What would change the README.** If P1 fails for any seed, the claim "the transformer beats Markov on hit rate" becomes "level with Markov". That is the most fragile claim, with a margin of half a point. If P5 or P6 fails, the best-system claim changes. Any failure is reported in the README beside the original number, and the original number stays.

## How

1. Add `fresh_sessions(sessions, used=20_000, seed=0)` to `evaluate.py`. It returns the test sittings that `sample_sessions` did not pick. Add a test that the two sets are disjoint and together make up the whole test file.
2. Add `run_fresh.py`. It loads the frozen models, builds Markov and popularity once, and scores every system on every fresh sitting in one pass. It writes:
   - `reports/fresh_test.json`: per-system intervals, a paired interval for each prediction, a pass/fail per prediction, and the size check.
   - `data/processed/fresh_scores.parquet`: per-sitting scores, so later analysis does not need to score again.
3. Commit this plan and the code **before** running. Do a dry run on 500 fresh sittings that prints timings only, no scores. Then run once in full.
4. Write the result into the README under a new "Confirmation on untouched test sittings" section, then update the abstract and study guide.

**Cost.** Measured on the laptop with two CPU threads, per 500 fresh sittings: Markov 1.0 s, a transformer blend 2.3 s, the GRU blend 3.7 s. Four transformer blends, the GRU blend, Markov and popularity over all 111,571 sittings come to about an hour. No GPU is needed.

## Out of scope

- **Co-occurrence.** It is not part of any claim, and scoring it on 111,571 sittings may take longer than the rest put together. Leave it out unless a dry run shows it is cheap.
- **Slices on the fresh set.** These could be added later from `fresh_scores.parquet` plus the question-level outcomes. They are not part of this check.

## Later: a new time period

ListenBrainz publishes daily dumps. Dumps after 7 December would give sittings from days no model or decision has touched. They could be scored with the same frozen models and the same vocabulary, with songs outside the vocabulary handled as now. That would test time as well as sample reuse. It needs a download and a session build, so it is a separate step.

## Addendum, 11 December 2026: slices on the untouched sittings

Written and committed before any slice is computed on the untouched sittings. The headline run above did not include slices. This addendum runs the same slice analysis (`run_slices --fresh`) on the same 111,571 sittings for the larger GRU with its blend (weight 0.6), and for the width-128 transformer, seeds 0, 1 and 2, each with its blend (weights 0.3, 0.4, 0.2). Models, weights, slice definitions and cut points are unchanged.

Each prediction passes if its paired 95% interval is on the predicted side of zero. The transformer predictions must hold for each seed separately. They are the slice findings that held in all three seeds on the used sample (README, "Where the transformer differs from Markov").

| # | Prediction | Basis on the used 20,000 |
|---|---|---|
| S1 | Transformer beats Markov on pairs never seen in training | +0.055 to +0.057 |
| S2 | Transformer is behind Markov on pairs seen in training | -0.062 to -0.072 |
| S3 | Transformer is behind Markov when 1 song has been heard | -0.008 to -0.011 |
| S4 | Transformer beats Markov when 10 or more songs have been heard | +0.021 to +0.024 |
| S5 | Transformer blend beats Markov in every one of the 25 slice labels | smallest gap +0.011 |
| S6 | GRU blend beats Markov in every one of the 25 slice labels | smallest gap +0.007 |
| S7 | GRU is behind Markov on seen pairs and ahead on unseen pairs | -0.151; +0.030 |
| S8 | Transformer beats the GRU in every songs-heard band (1, 2 to 4, 5 to 9, 10 or more), and its lead varies by less than 0.01 across the four bands | +0.033 to +0.040 in every band, range at most 0.006 |

No prediction for the transformer against Markov on answers ranked below 10,000. It was -0.003, +0.000 and -0.002 across seeds and is read as level. The other slices (listener taste, training history, replays, sitting length, answer popularity above rank 10,000) are reported as they come out.

S8 has no interval of its own: the band-to-band range is a description. Each band's transformer-minus-GRU difference gets a paired interval, as the S1 to S7 gaps do.
