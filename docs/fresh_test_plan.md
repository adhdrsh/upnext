# Plan: one confirmation run on untouched test sittings

Status: **run once on 11 December 2026. All seven predictions held** (18 checks). Results are in the README section "Confirmation on untouched test sittings" and in `reports/fresh_test.json`.

This plan was committed (`d69020f`) before any untouched sitting was scored, and the scorer (`9d15da0`) before the full run. Apart from this status note, the text below is unchanged from that commit, so the predictions are as they were fixed in advance.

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
