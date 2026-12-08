"""Two checks for src/upnext/gru.py.

1. Shapes: the model returns (batch, length, num_items + 1).
2. Overfit: it can memorise ten tiny sittings. A model that cannot drive the
   loss near zero on ten examples has a bug; find it here, not after an hour
   of training on real data.

    .venv/bin/python scripts/check_gru.py
"""
import torch
from torch import nn

from upnext.gru import PAD, GRUModel

torch.manual_seed(0)
NUM_ITEMS = 50

# Ten sittings of different lengths. Songs are numbered 1..NUM_ITEMS; 0 is PAD.
sittings = [torch.randint(1, NUM_ITEMS + 1, (int(n),)) for n in torch.randint(3, 9, (10,))]
batch = nn.utils.rnn.pad_sequence(sittings, batch_first=True, padding_value=PAD)

inputs = batch[:, :-1]   # every song except the last
targets = batch[:, 1:]   # the song that came next at each position

model = GRUModel(NUM_ITEMS)
scores = model(inputs)
expected = (inputs.shape[0], inputs.shape[1], NUM_ITEMS + 1)
assert tuple(scores.shape) == expected, f"shape is {tuple(scores.shape)}, expected {expected}"
print(f"1. shapes OK: {tuple(scores.shape)}")

# ignore_index=PAD leaves padded positions out of the loss.
loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for step in range(301):
    scores = model(inputs)
    loss = loss_fn(scores.reshape(-1, NUM_ITEMS + 1), targets.reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        print(f"   step {step:3d}  loss {loss.item():.4f}")

real = targets != PAD
accuracy = (scores.argmax(-1)[real] == targets[real]).float().mean().item()
print(f"2. final loss {loss.item():.4f}, accuracy on the ten sittings {accuracy:.0%}")
assert loss.item() < 0.1 and accuracy > 0.95, "did not memorise ten sittings: there is a bug in the model"
print("Both checks passed.")
