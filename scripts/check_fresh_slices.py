"""Check slice predictions S1 to S8 (docs/fresh_test_plan.md, addendum) on the untouched sittings.

Reads the four slice reports made by `run_slices --fresh` and their question caches, and writes
reports/fresh_slices_check.json. Also checks that each report's overall scores agree with
reports/fresh_test.json, which scored the same sittings with different code.

    .venv/bin/python scripts/check_fresh_slices.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from upnext.evaluate import paired_diff_ci
from upnext.slices import fresh_rows, load_sessions_with_meta, tag_questions

ROOT = Path(__file__).resolve().parents[1]
REPORTS, PROCESSED = ROOT / "reports", ROOT / "data" / "processed"
SEEDS = {0: "sasrec", 1: "sasrec_s1", 2: "sasrec_s2"}
SEEN, UNSEEN = "yes: this song followed the last one before", "no: never seen in that order"
BANDS = ("1", "2 to 4", "5 to 9", "10 or more")


def row(report, column, label):
    rows = [r for r in report[column] if str(r["label"]) == label]
    assert len(rows) == 1, f"no single row {label!r} in {column!r}: {[r['label'] for r in report[column]]}"
    return rows[0]


def check(pid, what, d, sign):
    passed = d["lo"] > 0 if sign > 0 else d["hi"] < 0
    return {"id": pid, "prediction": what, "difference": d, "passed": bool(passed)}


def main() -> None:
    gru = json.loads((REPORTS / "slices_fresh_gru.json").read_text())
    tr = {s: json.loads((REPORTS / f"slices_fresh_{n}.json").read_text()) for s, n in SEEDS.items()}
    fresh = json.loads((REPORTS / "fresh_test.json").read_text())["systems"]

    # The two scorers must agree on the same sittings.
    agree = {}
    for s, rep in tr.items():
        for mine, theirs in (("sasrec", f"sasrec_128_s{s}"), ("blend", f"blend_sasrec_128_s{s}"), ("markov", "markov")):
            agree[f"seed {s} {mine}"] = abs(rep["_setup"]["overall"][mine] - fresh[theirs]["hit@20"]["mean"])
    for mine, theirs in (("gru", "gru"), ("blend", "blend_gru"), ("markov", "markov")):
        agree[f"gru run {mine}"] = abs(gru["_setup"]["overall"][mine] - fresh[theirs]["hit@20"]["mean"])
    assert max(agree.values()) < 1e-9, f"slice and fresh scorers disagree: {agree}"

    results = []
    for s, rep in tr.items():
        pair, heard = "pair seen in training", "songs heard so far"
        results += [
            check("S1", f"seed {s}: transformer beats Markov on unseen pairs", row(rep, pair, UNSEEN)["sasrec_minus_markov"], +1),
            check("S2", f"seed {s}: transformer behind Markov on seen pairs", row(rep, pair, SEEN)["sasrec_minus_markov"], -1),
            check("S3", f"seed {s}: transformer behind Markov after 1 song", row(rep, heard, "1")["sasrec_minus_markov"], -1),
            check("S4", f"seed {s}: transformer beats Markov after 10 or more", row(rep, heard, "10 or more")["sasrec_minus_markov"], +1),
        ]
        labels = [(c, r) for c in rep if c != "_setup" for r in rep[c]]
        worst = min(labels, key=lambda cr: cr[1]["blend_minus_markov"]["lo"])
        results.append({"id": "S5", "prediction": f"seed {s}: transformer blend beats Markov in every label",
                        "labels": len(labels), "smallest_gap": min(r["blend_minus_markov"]["mean"] for _, r in labels),
                        "lowest_interval_end": {"slice": worst[0], "label": str(worst[1]["label"]), **worst[1]["blend_minus_markov"]},
                        "passed": all(r["blend_minus_markov"]["lo"] > 0 for _, r in labels)})
    labels = [(c, r) for c in gru if c != "_setup" for r in gru[c]]
    worst = min(labels, key=lambda cr: cr[1]["blend_minus_markov"]["lo"])
    results.append({"id": "S6", "prediction": "GRU blend beats Markov in every label", "labels": len(labels),
                    "smallest_gap": min(r["blend_minus_markov"]["mean"] for _, r in labels),
                    "lowest_interval_end": {"slice": worst[0], "label": str(worst[1]["label"]), **worst[1]["blend_minus_markov"]},
                    "passed": all(r["blend_minus_markov"]["lo"] > 0 for _, r in labels)})
    results += [check("S7", "GRU behind Markov on seen pairs", row(gru, "pair seen in training", SEEN)["gru_minus_markov"], -1),
                check("S7", "GRU beats Markov on unseen pairs", row(gru, "pair seen in training", UNSEEN)["gru_minus_markov"], +1)]

    # S8: transformer minus GRU by songs heard, paired by sitting, from the two question tables.
    sessions = PROCESSED / "sessions"
    train = pd.read_parquet(sessions / "train.parquet").sort_values(["session_id", "pos"])
    sittings = fresh_rows(load_sessions_with_meta(sessions / "test.parquet"))
    num_items = len(pd.read_parquet(sessions / "vocab.parquet", columns=["idx"]))
    g = pd.read_parquet(PROCESSED / "questions_fresh_gru.parquet")
    for s, n in SEEDS.items():
        q = pd.read_parquet(PROCESSED / f"questions_fresh_{n}.parquet")
        assert (q["sitting"].to_numpy() == g["sitting"].to_numpy()).all() and (q["t"].to_numpy() == g["t"].to_numpy()).all()
        q = tag_questions(q.assign(gru=g["gru"].to_numpy()), sittings, train, num_items)
        bands = {}
        for band in BANDS:
            per = q[q["songs heard so far"].astype(str) == band].groupby("sitting")[["sasrec", "gru"]].mean()
            bands[band] = paired_diff_ci(per["sasrec"].to_numpy(), per["gru"].to_numpy())
        means = [d["mean"] for d in bands.values()]
        results.append({"id": "S8", "prediction": f"seed {s}: transformer beats GRU in every songs-heard band, lead varies by < 0.01",
                        "bands": bands, "range": max(means) - min(means),
                        "passed": all(d["lo"] > 0 for d in bands.values()) and max(means) - min(means) < 0.01})

    unpredicted = {s: row(rep, "answer popularity", "ranks 10,001 and below")["sasrec_minus_markov"] for s, rep in tr.items()}
    out = {"_setup": {"plan": "docs/fresh_test_plan.md (addendum)", "sittings": gru["_setup"]["sittings"],
                      "questions": gru["_setup"]["questions"], "scorers_agree_to": max(agree.values())},
           "predictions": results, "all_passed": all(r["passed"] for r in results),
           "unpredicted_rare_answers_transformer_minus_markov": unpredicted}
    (REPORTS / "fresh_slices_check.json").write_text(json.dumps(out, indent=2))
    for r in results:
        d = r.get("difference")
        detail = (f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]" if d else
                  f"range {r['range']:.4f}, bands " + ", ".join(f"{b} {v['mean']:+.4f}" for b, v in r["bands"].items()) if "bands" in r else
                  f"{r['labels']} labels, smallest gap {r['smallest_gap']:+.4f}, lowest interval end {r['lowest_interval_end']['lo']:+.4f}")
        print(f"{r['id']} {'pass' if r['passed'] else 'FAIL'}  {r['prediction']:<62} {detail}")
    for s, d in unpredicted.items():
        print(f"--   (no prediction) seed {s}: transformer minus Markov, answers ranked below 10,000  {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
    print(f"scorers agree to {max(agree.values()):.1e}; saved reports/fresh_slices_check.json")


if __name__ == "__main__":
    main()
