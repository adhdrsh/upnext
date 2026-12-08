#!/bin/bash
# Pack the code and the session files into one zip for a cloud GPU notebook
# (Kaggle or Colab). The zip holds no raw listens and no user column.
#
#   bash scripts/make_cloud_bundle.sh        ->  dist/upnext_cloud.zip
set -eu
cd "$(dirname "$0")/.."
SESS="${1:-data/processed/sessions}"
rm -rf dist/bundle && mkdir -p dist/bundle/sessions
cp -R src pyproject.toml dist/bundle/
find dist/bundle -name __pycache__ -o -name "*.egg-info" | xargs rm -rf
# Keep only the columns training needs; drop the user id column.
.venv/bin/python - "$SESS" <<'PY'
import sys, pandas as pd
src = sys.argv[1]
for name in ("train", "test"):
    df = pd.read_parquet(f"{src}/{name}.parquet", columns=["session_id", "pos", "item_idx"])
    df.to_parquet(f"dist/bundle/sessions/{name}.parquet", compression="zstd", index=False)
pd.read_parquet(f"{src}/vocab.parquet", columns=["idx"]).to_parquet("dist/bundle/sessions/vocab.parquet", index=False)
PY
(cd dist/bundle && rm -f ../upnext_cloud.zip && zip -qr ../upnext_cloud.zip .)
rm -rf dist/bundle
ls -lh dist/upnext_cloud.zip
