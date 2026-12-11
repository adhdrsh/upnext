#!/bin/bash
# Pack what the Kaggle run of all-songs plan step 8 needs into one zip (notebooks/train_open_gpu.ipynb):
#   sessions_5/     the transformer's sittings (songs with 5+ training plays): it trains on these
#   sessions_open/  sittings over every song: the questions it is scored on
#   hybrid/         to_model.npy, val_open.npy, markov_tune/ (from `python -m upnext.open_hybrid prepare`)
#                   and markov_open/ (from `python -m upnext.markov_table`)
#   src/            the code
# The zip holds no raw listens, no song names and no user column.
#
#   bash scripts/make_open_bundle.sh        ->  dist/upnext_open.zip
set -eu
cd "$(dirname "$0")/.."
P=data/processed
for f in $P/sessions_5/train.parquet $P/sessions_open/test.parquet $P/hybrid/to_model.npy $P/hybrid/val_open.npy \
         $P/hybrid/markov_tune/pairs.parquet $P/markov_open/pairs.parquet; do
  [ -f "$f" ] || { echo "missing $f: build it first (docs/all_songs_plan.md, steps 5 to 8)"; exit 1; }
done
B=dist/open_bundle
rm -rf "$B" && mkdir -p "$B/hybrid"
cp -R src pyproject.toml "$B/"
find "$B" -name __pycache__ -o -name "*.egg-info" | xargs rm -rf
cp $P/hybrid/to_model.npy $P/hybrid/val_open.npy $P/hybrid/prepare.json "$B/hybrid/"
cp -R $P/hybrid/markov_tune $P/markov_open "$B/hybrid/"
# Keep only the columns training and scoring need; drop the user column.
.venv/bin/python - "$B" <<'PY'
import json, os, sys, pandas as pd
out = sys.argv[1]
for name in ("sessions_5", "sessions_open"):
    os.makedirs(f"{out}/{name}", exist_ok=True)
    for split in ("train", "test"):
        df = pd.read_parquet(f"data/processed/{name}/{split}.parquet", columns=["session_id", "pos", "item_idx"])
        df.to_parquet(f"{out}/{name}/{split}.parquet", compression="zstd", index=False)
    pd.read_parquet(f"data/processed/{name}/vocab.parquet", columns=["idx"]).to_parquet(f"{out}/{name}/vocab.parquet", index=False)
    stats = json.load(open(f"data/processed/{name}/session_stats.json"))
    json.dump(stats, open(f"{out}/{name}/session_stats.json", "w"), indent=2)
PY
(cd "$B" && rm -f ../upnext_open.zip && zip -qr ../upnext_open.zip .)
rm -rf "$B"
ls -lh dist/upnext_open.zip
