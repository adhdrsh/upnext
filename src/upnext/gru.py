"""GRU next-song model.

Step 1 (done): the model class below.
Step 2 (next): a wrapper with fit(sessions) and recommend(prefix, k), so the
existing evaluation code can score it exactly like the baselines.

Check your work with:
    .venv/bin/python scripts/check_gru.py
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

PAD = 0  # item index 0 is reserved for padding; real songs are shifted up by 1


class GRUModel(nn.Module):
    """Embedding -> GRU -> one score per song.

    Shapes, with B = sittings in the batch, L = longest sitting, V = num_items + 1:
        input   items    (B, L)       integer song ids, PAD where a sitting is shorter
        output  scores   (B, L, V)    at each position, a score for every song
    """

    def __init__(self, num_items: int, emb_dim: int = 64, hidden: int = 128):
        super().__init__()
        # One row per song, plus the PAD row. padding_idx keeps the PAD row at zero
        # and stops it being trained.
        self.embedding = nn.Embedding(num_items + 1, emb_dim, padding_idx=PAD)
        # Reads the song vectors in order and keeps a running summary of size `hidden`.
        # batch_first=True means tensors are (batch, length, features).
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True)
        # Turns a summary into one score per song.
        self.output = nn.Linear(hidden, num_items + 1)

    def states(self, items: torch.Tensor) -> torch.Tensor:
        """The running summary at every position: (B, L) -> (B, L, hidden)."""
        vectors = self.embedding(items)      # (B, L)         -> (B, L, emb_dim)
        summaries, _ = self.gru(vectors)     # (B, L, emb_dim) -> (B, L, hidden); `_` is the final summary
        return summaries

    def forward(self, items: torch.Tensor) -> torch.Tensor:
        return self.output(self.states(items))   # (B, L, hidden) -> (B, L, V)


def holdout_indices(n: int, seed: int = 0, val_share: float = 0.02, max_val: int = 5000):
    """Which training sittings are held out for validation: (train indices, validation indices).

    fit() uses exactly this split, so other code (the blend) can tune on the
    same validation sittings the GRU never trained on.
    """
    import numpy as np

    order = np.random.default_rng(seed).permutation(n)
    n_val = min(max_val, max(1, int(n * val_share)))
    return order[n_val:], order[:n_val]


class GRURecommender:
    """Trains a GRUModel and exposes the same fit / recommend methods as the baselines.

    Training, in words:
      1. shift song ids up by 1 so that 0 can mean "padding"
      2. hold out a small random share of training sittings for validation
      3. each step: take a batch of sittings, predict the next song at every
         position, measure the error (cross-entropy), nudge the weights
      4. after each pass over the data (an epoch), score the validation
         sittings; keep the weights from the best epoch and stop when the
         score stops improving

    The test sittings are never seen here. Validation comes out of the training
    period, so choosing the number of epochs does not leak test information.
    """

    def __init__(self, emb_dim: int = 64, hidden: int = 128, lr: float = 1e-3, batch_size: int = 128,
                 max_epochs: int = 5, patience: int = 1, val_share: float = 0.02, max_val: int = 5000,
                 device: str = "auto", seed: int = 0, split_seed: int = 0, log_every: int = 500,
                 num_items: int = 0, num_sampled: int = 2000, checkpoint=None,
                 max_positions: int = 4000, resume=None, max_seconds=None):
        self.max_positions = max_positions
        # resume: a file holding the full training state (weights, optimiser, random states, epoch,
        # early-stopping counters), written after every epoch. If it exists when fit() starts, training
        # continues from it, and ends exactly as an uninterrupted run would (tested on the CPU).
        # max_seconds: stop before an epoch that would end past this budget, leaving the resume file.
        # Together they split a run longer than one cloud session into two. finished_ says whether
        # training reached its end (early stop or max_epochs) or only paused.
        self.resume, self.max_seconds, self.finished_ = resume, max_seconds, False
        # checkpoint: if given, the best weights so far are written to this path after
        # every epoch that improves, so an interrupted run still leaves a usable model.
        self.checkpoint = checkpoint
        # num_sampled: how many random "wrong" songs each training step is scored
        # against (see _loss). 0 means score against every song, which is exact
        # but took about 55 minutes per epoch on an 8 GB laptop.
        self.num_sampled = num_sampled
        # num_items: size of the song vocabulary. Pass it when test sittings may
        # contain songs that happen not to appear in the training sittings.
        self.num_items = num_items
        self.emb_dim, self.hidden, self.lr, self.batch_size = emb_dim, hidden, lr, batch_size
        self.max_epochs, self.patience, self.val_share, self.max_val = max_epochs, patience, val_share, max_val
        # seed: starting weights, dropout and the order of batches. split_seed: which training
        # sittings are held out for validation. They are separate so that retraining with another
        # seed keeps the same validation sittings (and the blend's tuning set) as every other run.
        self.seed, self.split_seed, self.log_every = seed, split_seed, log_every
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.history_ = []

    # ---- helpers -------------------------------------------------------
    KIND = "gru"

    def _build_model(self) -> nn.Module:
        """The network to train. A subclass with a different network overrides this and _extra_config.

        Whatever it returns needs: states(items) -> (B, L, hidden), an `output`
        Linear layer from hidden to one score per song, and forward = output(states).
        """
        return GRUModel(self.num_items_, self.emb_dim, self.hidden)

    def _extra_config(self) -> dict:
        """Constructor settings beyond emb_dim and hidden that load() needs to rebuild the network."""
        return {}

    def _batches(self, sessions, order, max_positions: int = 0):
        """Yield padded (inputs, targets) tensors. `order` is an array of session indices.

        max_positions caps sittings x length per batch. Scoring every song needs
        positions x 100,000 numbers: 256 sittings of 50 songs is 5 GB for the scores
        alone, which overflows a 16 GB GPU once gradients are added. A batch over
        the cap is split into smaller ones.
        """
        for start in range(0, len(order), self.batch_size):
            ids = order[start:start + self.batch_size]
            longest = max(len(sessions[i]) for i in ids) - 1
            per = len(ids) if not max_positions else max(1, min(len(ids), max_positions // longest))
            for sub in range(0, len(ids), per):
                chunk = [torch.as_tensor(sessions[i]) + 1 for i in ids[sub:sub + per]]
                padded = nn.utils.rnn.pad_sequence(chunk, batch_first=True, padding_value=PAD).to(self.device)
                yield padded[:, :-1], padded[:, 1:]

    def _loss(self, inputs, targets):
        """Cross-entropy over real (non-padding) positions only.

        Scores are computed just for those positions: scoring every padded
        position against 100,000 songs would waste most of the memory.
        """
        summaries = self.model_.states(inputs)
        real = targets != PAD
        states, wanted = summaries[real], targets[real]
        if not self.num_sampled:
            return nn.functional.cross_entropy(self.model_.output(states), wanted)
        # Sampled softmax. Instead of comparing the true song with all 100,000,
        # compare it with a few thousand: every song that is a target somewhere
        # in this batch (so popular songs show up often, as they should) plus
        # `num_sampled` songs drawn at random. Far cheaper, slightly approximate.
        # Scoring at validation and test time still uses every song.
        random_songs = torch.randint(1, self.num_items_ + 1, (self.num_sampled,), device=wanted.device)
        candidates = torch.unique(torch.cat([wanted, random_songs]))      # sorted, no repeats
        scores = states @ self.model_.output.weight[candidates].T + self.model_.output.bias[candidates]
        return nn.functional.cross_entropy(scores, torch.searchsorted(candidates, wanted))

    @torch.no_grad()
    def _validate(self, sessions, k: int = 20):
        self.model_.eval()
        hits = total = 0
        loss_sum = 0.0
        for inputs, targets in self._batches(sessions, range(len(sessions)), self.max_positions):
            summaries = self.model_.states(inputs)
            real = targets != PAD
            scores = self.model_.output(summaries[real])
            loss_sum += nn.functional.cross_entropy(scores, targets[real], reduction="sum").item()
            scores[:, PAD] = float("-inf")
            hits += (scores.topk(k, dim=-1).indices == targets[real].unsqueeze(-1)).any(-1).sum().item()
            total += int(real.sum())
        self.model_.train()
        return loss_sum / total, hits / total

    # ---- public API ----------------------------------------------------
    def fit(self, sessions) -> "GRURecommender":
        import copy
        import time

        import numpy as np

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.num_items_ = max(self.num_items, int(max(int(s.max()) for s in sessions)) + 1)
        rng.permutation(len(sessions))  # kept so that seed 0 shuffles exactly as before split_seed existed
        train_idx, val_idx = holdout_indices(len(sessions), self.split_seed, self.val_share, self.max_val)
        val = [sessions[i] for i in val_idx]

        self.model_ = self._build_model().to(self.device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        best_hit, best_state, bad_epochs = -1.0, None, 0
        first_epoch, stopped, session_start = 1, False, time.time()
        if self.resume is not None and Path(self.resume).exists():
            saved = torch.load(self.resume, map_location="cpu", weights_only=False)
            self.model_.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            best_hit, best_state, bad_epochs = saved["best_hit"], saved["best_state"], saved["bad_epochs"]
            self.history_ = saved["history"]
            rng.bit_generator.state = saved["numpy_rng"]
            torch.set_rng_state(saved["torch_rng"])
            if saved.get("cuda_rng") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(saved["cuda_rng"])
            first_epoch, stopped = saved["epoch"] + 1, saved["stopped"]
            print(f"resumed from {self.resume} after epoch {saved['epoch']} (best val hit@20 {best_hit:.4f})", flush=True)

        def save_state(epoch, stopped):
            if self.resume is None:
                return
            state = {"model": self.model_.state_dict(), "optimizer": optimizer.state_dict(), "best_hit": best_hit,
                     "best_state": best_state, "bad_epochs": bad_epochs, "history": self.history_,
                     "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                     "epoch": epoch, "stopped": stopped}
            tmp = Path(str(self.resume) + ".tmp")
            torch.save(state, tmp)
            tmp.replace(self.resume)  # never leave a half-written file behind

        self.finished_ = True
        for epoch in range(first_epoch, self.max_epochs + 1):
            if stopped:
                break
            if self.max_seconds is not None and epoch > first_epoch:
                last = self.history_[-1]["seconds"]
                if time.time() - session_start + 1.1 * last > self.max_seconds:
                    print(f"time budget: epoch {epoch} would end past {self.max_seconds / 3600:.1f} h; pausing "
                          f"with the training state in {self.resume}", flush=True)
                    self.finished_ = False
                    break
            started, running, steps = time.time(), 0.0, 0
            # Group sittings of similar length into the same batch (less padding), then shuffle the batches.
            shuffled = rng.permutation(train_idx)
            by_len = shuffled[np.argsort([len(sessions[i]) for i in shuffled], kind="stable")]
            blocks = [by_len[i:i + self.batch_size] for i in range(0, len(by_len), self.batch_size)]
            epoch_order = np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])
            # The cap only matters when every song is scored; sampled training is small already.
            cap = 0 if self.num_sampled else self.max_positions
            for inputs, targets in self._batches(sessions, epoch_order, cap):
                loss = self._loss(inputs, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running += loss.item()
                steps += 1
                if self.log_every and steps % self.log_every == 0:
                    print(f"  epoch {epoch} step {steps} (about {len(blocks)} per epoch)  train loss {running / steps:.4f}  "
                          f"({time.time() - started:.0f}s)", flush=True)
            val_loss, val_hit = self._validate(val)
            self.history_.append({"epoch": epoch, "train_loss": running / max(steps, 1), "val_loss": val_loss,
                                  "val_hit@20": val_hit, "seconds": time.time() - started})
            print(f"epoch {epoch}: train loss {running / max(steps, 1):.4f}  val loss {val_loss:.4f}  "
                  f"val hit@20 {val_hit:.4f}  ({time.time() - started:.0f}s)", flush=True)
            if val_hit > best_hit:
                best_hit, bad_epochs = val_hit, 0
                best_state = copy.deepcopy({k: v.cpu() for k, v in self.model_.state_dict().items()})
                if self.checkpoint is not None:
                    self.save(self.checkpoint)
            else:
                bad_epochs += 1
                if bad_epochs > self.patience:
                    print("validation stopped improving; stopping early", flush=True)
                    stopped = True
            save_state(epoch, stopped)
        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    @torch.no_grad()
    def recommend_all(self, session, k: int):
        """Top-k for every prefix of one sitting in a single pass.

        Row t-1 is the answer to "given session[:t], what comes next?". A GRU
        reads left to right, so the summary at position t has only seen songs
        up to t: this is the same question recommend() answers, asked for all
        prefixes at once.
        """
        items = (torch.as_tensor(session[:-1]) + 1).unsqueeze(0).to(self.device)
        scores = self.model_(items)[0]
        scores[:, PAD] = float("-inf")
        return (scores.topk(k, dim=-1).indices - 1).cpu().numpy()

    @torch.no_grad()
    def recommend(self, prefix, k: int):
        items = (torch.as_tensor(prefix) + 1).unsqueeze(0).to(self.device)
        scores = self.model_(items)[0, -1]
        scores[PAD] = float("-inf")
        return (scores.topk(k).indices - 1).cpu().numpy()

    @torch.no_grad()
    def probabilities_all(self, session) -> torch.Tensor:
        """Probability of every song at every position of one sitting: (len - 1, num_items).

        Row t-1 answers "given session[:t], how likely is each song next?".
        Softmax turns the raw scores into probabilities that sum to 1, which is
        what makes them comparable with the Markov model's probabilities.
        """
        items = (torch.as_tensor(session[:-1]) + 1).unsqueeze(0).to(self.device)
        scores = self.model_(items)[0]
        scores[:, PAD] = float("-inf")
        return torch.softmax(scores, dim=-1)[:, 1:].cpu()  # drop the PAD column: column j is song j

    @classmethod
    def load(cls, path, device: str = "cpu") -> "GRURecommender":
        """Rebuild a trained recommender from a file written by save()."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        kind = saved.get("kind", "gru")
        assert kind == cls.KIND, f"{path} holds a {kind} model; load it with that model's class"
        rec = cls(saved["emb_dim"], saved["hidden"], device=device, num_items=saved["num_items"], **saved.get("extra", {}))
        rec.num_items_ = saved["num_items"]
        rec.model_ = rec._build_model()
        rec.model_.load_state_dict(saved["state"])
        rec.model_.to(rec.device).eval()
        rec.history_ = saved["history"]
        return rec

    def save(self, path) -> None:
        torch.save({"state": self.model_.state_dict(), "num_items": self.num_items_, "emb_dim": self.emb_dim,
                    "hidden": self.hidden, "history": self.history_, "kind": self.KIND, "extra": self._extra_config()}, path)
