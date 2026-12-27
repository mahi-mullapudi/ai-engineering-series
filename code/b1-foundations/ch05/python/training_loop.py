"""A correct, minimal PyTorch training loop with the five common bugs exposed.

Book 1, Chapter 5. Trains a two-layer network on synthetic data with a fixed
seed so the output is deterministic across runs.

    python training_loop.py
    pytest test_training_loop.py -q
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# region: model
class TinyNet(nn.Module):
    """Two linear layers with ReLU. Enough to overfit the synthetic set."""

    def __init__(self, in_features: int = 4, hidden: int = 32, out_features: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
# endregion: model


# region: data
def make_data(n: int = 200, seed: int = SEED) -> TensorDataset:
    """Synthetic regression: y = sum(x**2) + noise."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, generator=gen)
    y = (x**2).sum(dim=1, keepdim=True) + 0.1 * torch.randn(n, 1, generator=gen)
    return TensorDataset(x, y)
# endregion: data


# region: loop
def train(
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-2,
    seed: int = SEED,
) -> tuple[list[float], list[float]]:
    """The correct loop. Returns (train_losses, eval_losses) per epoch."""
    torch.manual_seed(seed)
    dataset = make_data(seed=seed)
    n_eval = len(dataset) // 5
    train_ds, eval_ds = random_split(dataset, [len(dataset) - n_eval, n_eval])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)

    model = TinyNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    train_losses: list[float] = []
    eval_losses: list[float] = []

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()          # Bug 1 if forgotten
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)  # .item() detaches (Bug 3)
        train_losses.append(epoch_loss / len(train_ds))

        # --- Eval ---
        model.eval()                       # Bug 2 if forgotten
        eval_loss = 0.0
        with torch.no_grad():
            for xb, yb in eval_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)  # Bug 4 if wrong device
                pred = model(xb)
                eval_loss += loss_fn(pred, yb).item() * len(xb)
        eval_losses.append(eval_loss / len(eval_ds))

    return train_losses, eval_losses
# endregion: loop


# region: bugs
def bug_no_zero_grad(epochs: int = 5, seed: int = SEED) -> list[float]:
    """Bug 1: gradients accumulate across batches."""
    torch.manual_seed(seed)
    dataset = make_data(seed=seed)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    model = TinyNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()
    losses = []
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            # optimizer.zero_grad()  <-- MISSING
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return losses


def bug_no_eval_mode() -> tuple[torch.Tensor, torch.Tensor]:
    """Bug 2: no_grad alone does not turn off dropout."""
    torch.manual_seed(SEED)
    model = nn.Dropout(p=0.5)
    x = torch.ones(32)
    with torch.no_grad():
        training_mode = model(x)
        model.eval()
        evaluation_mode = model(x)
    return training_mode, evaluation_mode


def bug_graph_leak(epochs: int = 3, seed: int = SEED) -> float:
    """Bug 3: accumulating loss as a tensor keeps every step's graph nodes."""
    torch.manual_seed(seed)
    dataset = make_data(seed=seed)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    model = TinyNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()
    total_loss = torch.tensor(0.0, device=DEVICE)  # BUG: will carry a graph
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss  # keeps grad_fn nodes alive, so memory grows
    return total_loss.item()


def bug_wrong_device() -> str:
    """Bug 4: data and model on different devices."""
    try:
        model = TinyNet().to(DEVICE)
        x = torch.randn(4, 4)  # CPU tensor, model may be on GPU
        if DEVICE.type != "cpu":
            _ = model(x)  # RuntimeError on GPU
    except RuntimeError as e:
        return str(e)
    return "no error (both on CPU)"


def bug_shuffle_eval() -> tuple[tuple[float, float], tuple[float, float]]:
    """Bug 5: equal batch weights give the wrong mean for uneven batches."""
    dataset = TensorDataset(torch.tensor([0.0, 0.0, 0.0, 0.0, 6.0]))

    def averages(order: Sequence[int]) -> tuple[float, float]:
        loader = DataLoader(dataset, batch_size=2, sampler=order)
        batch_means = []
        total_loss = 0.0
        for (losses,) in loader:
            mean = losses.mean().item()
            batch_means.append(mean)
            total_loss += mean * len(losses)
        return sum(batch_means) / len(batch_means), total_loss / len(dataset)

    return averages([0, 1, 2, 3, 4]), averages([4, 0, 1, 2, 3])
# endregion: bugs


def main() -> None:
    train_losses, eval_losses = train(epochs=10)
    print(f"Train loss: {train_losses[0]:.4f} -> {train_losses[-1]:.4f}")
    print(f"Eval  loss: {eval_losses[0]:.4f} -> {eval_losses[-1]:.4f}")
    print(f"Converged: {eval_losses[-1] < eval_losses[0]}")
    print(f"Bug 4 message: {bug_wrong_device()}")
    fixed, reordered = bug_shuffle_eval()
    print(f"Bug 5 unweighted loss: {fixed[0]:.1f} vs {reordered[0]:.1f}")
    print(f"Bug 5 sample-weighted loss: {fixed[1]:.1f} vs {reordered[1]:.1f}")


if __name__ == "__main__":
    main()
