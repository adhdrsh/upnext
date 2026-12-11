"""Transformer next-song model, in the style of SASRec (Kang and McAuley, 2018).

How it differs from the GRU:

  GRU          reads the sitting one song at a time and squeezes everything so
               far into one running summary. Old songs fade as new ones arrive.
  Transformer  at every position, looks back at ALL earlier songs directly and
               decides how much weight each one deserves ("attention"). Nothing
               has to survive being passed along a chain.

Everything around the network is shared with the GRU: the same training loop,
the same loss, the same validation and early stopping, the same save and load.
Only the part that turns a sitting into one vector per position is different,
so a difference in scores is a difference between the two networks.

Check your work with:
    .venv/bin/python scripts/check_sasrec.py
"""
from __future__ import annotations

import torch
from torch import nn

from .gru import PAD, GRURecommender


class SASRecModel(nn.Module):
    """Song vector + position vector -> attention layers -> one score per song.

    Shapes, with B = sittings in the batch, L = longest sitting, V = num_items + 1:
        input   items    (B, L)       integer song ids, PAD where a sitting is shorter
        output  scores   (B, L, V)    at each position, a score for every song
    """

    def __init__(self, num_items: int, dim: int = 128, layers: int = 2, heads: int = 2,
                 dropout: float = 0.2, max_len: int = 50):
        super().__init__()
        self.max_len = max_len
        self.embedding = nn.Embedding(num_items + 1, dim, padding_idx=PAD)
        # Attention by itself has no idea of order: it sees a bag of songs. Adding a
        # learned vector for "1st song", "2nd song", ... is what tells it the order.
        self.position = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)
        # Each layer: attention over earlier songs, then a small feed-forward network.
        # norm_first=True normalises before each step, which trains more steadily.
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=4 * dim, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, num_items + 1)

    def states(self, items: torch.Tensor, replace=None) -> torch.Tensor:
        """One vector per position, built only from that song and the ones before it: (B, L) -> (B, L, dim).

        replace: optional (mask (B, L), vectors (B, L, dim)). Where mask is True, the input song vector
        is swapped for the given one (an artist's average song vector, all-songs plan step 3).
        """
        length = items.shape[1]
        # Sittings here have at most 50 plays. A longer one reuses the last position vector.
        where = torch.arange(length, device=items.device).clamp(max=self.max_len - 1)
        x = self.embedding(items)
        if replace is not None:
            mask, vectors = replace
            x = torch.where(mask.unsqueeze(-1), vectors, x)
        x = self.dropout(x + self.position(where))
        # The causal mask: True means "may NOT look". Position t may look at 0..t,
        # never at t+1 onwards, otherwise the model could read the answer.
        # Padding sits at the END of a sitting, so real positions never see it,
        # and what the model outputs at padded positions is thrown away by the loss.
        future = torch.triu(torch.ones(length, length, dtype=torch.bool, device=items.device), diagonal=1)
        return self.norm(self.encoder(x, mask=future))

    def forward(self, items: torch.Tensor) -> torch.Tensor:
        return self.output(self.states(items))


class SASRecRecommender(GRURecommender):
    """Trains a SASRecModel. fit, recommend, recommend_all, probabilities_all, save and load come from GRURecommender.

    `emb_dim` is the width of the whole network: a transformer keeps one size
    throughout, so there is no separate `hidden` (it is set equal to emb_dim).
    """

    KIND = "sasrec"

    def __init__(self, emb_dim: int = 128, hidden=None, *args, layers: int = 2, heads: int = 2,
                 dropout: float = 0.2, max_len: int = 50, **kwargs):
        super().__init__(emb_dim, emb_dim, *args, **kwargs)
        self.layers, self.heads, self.dropout, self.max_len = layers, heads, dropout, max_len

    def _build_model(self) -> nn.Module:
        return SASRecModel(self.num_items_, self.emb_dim, self.layers, self.heads, self.dropout, self.max_len)

    def _extra_config(self) -> dict:
        return {"layers": self.layers, "heads": self.heads, "dropout": self.dropout, "max_len": self.max_len}


def load_model(path, device: str = "cpu") -> GRURecommender:
    """Load a saved GRU or transformer, whichever the file holds."""
    kind = torch.load(path, map_location="cpu", weights_only=True).get("kind", "gru")
    return {"gru": GRURecommender, "sasrec": SASRecRecommender}[kind].load(path, device)
