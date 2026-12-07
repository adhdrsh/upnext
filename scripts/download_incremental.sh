#!/bin/bash
# Download every daily (incremental) ListenBrainz Parquet dump the mirror still holds.
# The mirror keeps about 15 days. Re-running resumes partial files and skips finished ones.
#
#   bash scripts/download_incremental.sh [dest_dir]
set -u
BASE="https://data.metabrainz.org/pub/musicbrainz/listenbrainz/incremental/"
DEST="${1:-data/raw/incremental}"
mkdir -p "$DEST"

for dir in $(curl -sL -m 60 "$BASE" | grep -oE 'href="listenbrainz-dump-[^"]+/"' | sed -E 's/href="|"|\///g'); do
    id="${dir#listenbrainz-dump-}"
    file="listenbrainz-spark-dump-$id.tar"
    url="$BASE$dir/$file"
    size=$(curl -sIL -m 30 "$url" | grep -i '^content-length' | tr -dc 0-9)
    # Dumps with no listens are a few KB; skip them.
    if [ "${size:-0}" -lt 1000000 ]; then continue; fi
    have=$(stat -f%z "$DEST/$file" 2>/dev/null || echo 0)
    if [ "$have" -eq "$size" ]; then echo "have $file"; continue; fi
    echo "get  $file ($((size / 1048576)) MB)"
    curl -sSL -C - --retry 5 --retry-delay 10 -o "$DEST/$file" "$url" || echo "FAILED $file"
done
echo "done: $(du -sh "$DEST" | cut -f1) in $DEST"
