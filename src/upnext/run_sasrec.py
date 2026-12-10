"""Train the transformer (SASRec-style) and score it against the Markov baseline.

The same script as run_gru with the transformer selected; all of its flags apply.

Usage:
    python -m upnext.run_sasrec data/processed/sessions --k 20 --emb-dim 128 --num-sampled 0
"""
from .run_gru import main

if __name__ == "__main__":
    main("sasrec")
