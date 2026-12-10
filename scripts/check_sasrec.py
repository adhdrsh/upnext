"""Three checks for src/upnext/sasrec.py.

1. Shapes: the model returns (batch, length, num_items + 1).
2. No peeking: changing a LATER song must not change the scores at an EARLIER
   position. If it does, the causal mask is broken and the model can read the
   answer, which would make every result meaningless.
3. Overfit: it can memorise ten tiny sittings.

    .venv/bin/python scripts/check_sasrec.py
"""
import torch
from torch import nn

from upnext.gru import PAD
from upnext.sasrec import SASRecModel

torch.manual_seed(0)
NUM_ITEMS = 50

sittings = [torch.randint(1, NUM_ITEMS + 1, (int(n),)) for n in torch.randint(3, 9, (10,))]
batch = nn.utils.rnn.pad_sequence(sittings, batch_first=True, padding_value=PAD)
inputs, targets = batch[:, :-1], batch[:, 1:]

model = SASRecModel(NUM_ITEMS, dim=32, dropout=0.0)
scores = model(inputs)
expected = (inputs.shape[0], inputs.shape[1], NUM_ITEMS + 1)
assert tuple(scores.shape) == expected, f"shape is {tuple(scores.shape)}, expected {expected}"
print(f"1. shapes OK: {tuple(scores.shape)}")

model.eval()
with torch.no_grad():
    changed = inputs.clone()
    changed[:, 3:] = torch.randint(1, NUM_ITEMS + 1, changed[:, 3:].shape)   # rewrite songs from position 3 on
    before, after = model(inputs), model(changed)
assert torch.allclose(before[:, :3], after[:, :3], atol=1e-5), "earlier positions changed: the model can see the future"
assert not torch.allclose(before[:, 3:], after[:, 3:], atol=1e-5), "later positions did not change at all"
print("2. no peeking OK: positions 0 to 2 ignore everything after them")

model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
for step in range(300):
    real = targets != PAD
    loss = nn.functional.cross_entropy(model(inputs)[real], targets[real])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
assert loss.item() < 0.1, f"loss only reached {loss.item():.3f}: the model cannot memorise ten sittings"
print(f"3. overfit OK: loss {loss.item():.4f} after 300 steps")
