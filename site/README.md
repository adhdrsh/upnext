---
title: upnext
emoji: 🎵
colorFrom: indigo
colorTo: pink
sdk: static
pinned: false
short_description: What plays next? Markov vs a transformer on real listening
---

# upnext: what plays next?

Three systems guess the next song from the songs played so far in a listening sitting, trained on two weeks of [ListenBrainz](https://listenbrainz.org) listening (CC0):

- **Markov:** whatever most often followed the last song.
- **A transformer:** a SASRec-style model over the 425,461 songs played five times or more.
- **The blend of the two:** the best of the three on held-out test days (hit rate at 20: 0.307, against 0.287 for Markov and 0.250 for the transformer).

This is a static copy. Its answers were precomputed by the real systems for a few hundred starting songs, each followed by any song recommended after it, plus a set of real test sittings to replay step by step.
