"""Training loop for ChurnLSTM.

Runs the full pipeline (load → label → features → sequences → split),
trains with early stopping, and saves the best checkpoint to models/lstm.pt.

Class imbalance (13:1) is handled via BCEWithLogitsLoss pos_weight=13.0,
which up-weights the minority churn class during gradient updates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import load_raw
from src.features import build_daily_features, build_sequences
from src.labels import generate_labels
from src.model import ChurnLSTM
from src.train_test_split import time_split

MODELS_DIR = Path(__file__).parent.parent / "models"
CHECKPOINT_PATH = MODELS_DIR / "lstm.pt"

# Training hyper-parameters
BATCH_SIZE: int = 256
LR: float = 1e-3
MAX_EPOCHS: int = 50
PATIENCE: int = 5
POS_WEIGHT: float = 13.0  # mirrors 13:1 class imbalance in training sequences


def _to_tensor(X: np.ndarray, y: np.ndarray) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(y).float().unsqueeze(1),
    )


def train(
    epochs: int = MAX_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    patience: int = PATIENCE,
    pos_weight: float = POS_WEIGHT,
    device: str | None = None,
) -> tuple[ChurnLSTM, dict]:
    """Run the full training pipeline and return the best model + history.

    Args:
        epochs: Maximum training epochs.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        patience: Early-stopping patience (epochs without val-loss improvement).
        pos_weight: BCEWithLogitsLoss positive class weight.
        device: 'cuda', 'mps', or 'cpu'. Auto-detected when None.

    Returns:
        model: Best ChurnLSTM (weights restored from best epoch).
        history: Dict with 'train_loss' and 'val_loss' lists.
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    dev = torch.device(device)
    print(f"Device: {dev}")

    # ── data ──────────────────────────────────────────────────────────────────
    df = load_raw()
    labels = generate_labels(df)
    daily = build_daily_features(df)
    X, y, user_ids = build_sequences(daily, labels)
    X_train, X_test, y_train, y_test = time_split(X, y)

    train_loader = DataLoader(
        _to_tensor(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        _to_tensor(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
    )

    # ── model ─────────────────────────────────────────────────────────────────
    model = ChurnLSTM().to(dev)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=dev)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # ── training loop ─────────────────────────────────────────────────────────
    MODELS_DIR.mkdir(exist_ok=True)
    best_val_loss = float("inf")
    epochs_no_improve = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = _run_epoch(model, train_loader, criterion, optimizer, dev, train=True)

        model.eval()
        val_loss = _run_epoch(model, val_loader, criterion, optimizer, dev, train=False)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        improved = val_loss < best_val_loss
        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:3d}/{epochs}  "
            f"train={train_loss:.4f}  val={val_loss:.4f}{marker}"
        )

        if improved:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    # Restore best weights
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=dev, weights_only=True))
    print(f"\nBest val loss : {best_val_loss:.4f}")
    print(f"Checkpoint    : {CHECKPOINT_PATH}")
    return model, history


def _run_epoch(
    model: ChurnLSTM,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    train: bool,
) -> float:
    total_loss = 0.0
    with torch.set_grad_enabled(train):
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)


if __name__ == "__main__":
    train()
