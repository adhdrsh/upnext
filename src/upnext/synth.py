"""Fake listens in the real dump format, for tests and for trying the pipeline
before the real download finishes.

Songs belong to "albums". Within a session a listener mostly plays the next
track of the current album, sometimes jumps. So order carries real signal:
MarkovNext should beat SessionCooc, which should beat Popularity. If that
ordering ever breaks on this data, the evaluation code is wrong.

Usage:
    python -m upnext.synth data/raw/synth --users 300
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def make_listens(out_dir: Path, users: int = 300, albums: int = 200, tracks_per_album: int = 10,
                 days: int = 60, end_ts: int = 1_780_000_000, seed: int = 0) -> int:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Long-tailed but not degenerate: the 10th album is ~6x less popular than the 1st.
    album_pop = 1.0 / np.arange(1, albums + 1) ** 0.8
    album_pop /= album_pop.sum()
    start = end_ts - days * 86_400
    written = 0
    with open(out_dir / "0.listens", "w") as fh:
        for u in range(users):
            t = start + int(rng.integers(0, 86_400))
            while t < end_ts:
                album = int(rng.choice(albums, p=album_pop))
                track = int(rng.integers(0, tracks_per_album))
                for _ in range(int(rng.integers(2, 15))):
                    mbid = f"00000000-0000-4000-8000-{album:06d}{track:06d}"
                    listen = {
                        "user_name": f"user{u}",
                        "listened_at": t,
                        "track_metadata": {
                            "track_name": f"Track {track}",
                            "artist_name": f"Artist {album}",
                            # 10% of listens have no id, like real unmapped listens
                            "mbid_mapping": {"recording_mbid": mbid} if rng.random() > 0.1 else None,
                        },
                    }
                    fh.write(json.dumps(listen) + "\n")
                    written += 1
                    t += int(rng.integers(150, 300))
                    if rng.random() < 0.8:
                        track = (track + 1) % tracks_per_album
                    else:
                        album = int(rng.choice(albums, p=album_pop))
                        track = int(rng.integers(0, tracks_per_album))
                t += int(rng.exponential(1.5 * 86_400)) + 3_600  # gap until the next session
    return written


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--users", type=int, default=300)
    args = ap.parse_args()
    print(f"wrote {make_listens(args.out_dir, users=args.users):,} listens to {args.out_dir}")


if __name__ == "__main__":
    main()
