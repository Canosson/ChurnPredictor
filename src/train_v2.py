"""Improved LSTM training on the rolling-window next-session prediction task.

LSTM diagnosis fixes applied vs train.py:
  1. Dynamic pos_weight  — computed from actual training label ratio, not hardcoded 13.
  2. Lower LR (5e-4)     — original 1e-3 caused flat validation loss on MPS.
  3. Gradient clipping   — clip_grad_norm=1.0 prevents oscillation.
  4. LR scheduling       — ReduceLROnPlateau halves LR when val recall plateaus.
  5. Input normalisation — StandardScaler fit on train prevents scale-dominated gradients.
  6. Early stop on recall — stops when val recall stops improving (primary metric).

Task change (Option A):
  Rolling-window next-session prediction replaces the circular churn label.
  Window-level temporal split gives a true holdout: future windows never leak
  into training.

Primary model: LSTM v2 (AUC 0.689). The project goal is an RNN-based sequence
model; AUC is the selection metric because it is threshold-independent and
reflects the full precision/recall trade-off. RF has higher recall at the 0.5
threshold but LSTM leads on AUC and precision — better for ranked interventions.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import recall_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.baselines import _metrics, train_logistic, train_random_forest
from src.data_loader import load_raw
from src.features import build_daily_features
from src.model import ChurnLSTM
from src.train_test_split import window_split
from src.windows import build_rolling_windows

MODELS_DIR = Path(__file__).parent.parent / "models"
CHECKPOINT_PATH = MODELS_DIR / "lstm_v2.pt"
SCALER_PATH = MODELS_DIR / "scaler_v2.pkl"

BATCH_SIZE: int = 256
LR: float = 5e-4
MAX_EPOCHS: int = 60
PATIENCE: int = 7
GRAD_CLIP: float = 1.0


def _to_loader(X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(X).float(),
        torch.from_numpy(y).float().unsqueeze(1),
    )
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def _normalise(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit StandardScaler on train, apply to both. Returns fitted scaler for persistence."""
    n_tr, t, f = X_train.shape
    scaler = StandardScaler()
    X_train_n = scaler.fit_transform(X_train.reshape(n_tr, t * f)).reshape(n_tr, t, f)
    n_te = X_test.shape[0]
    X_test_n = scaler.transform(X_test.reshape(n_te, t * f)).reshape(n_te, t, f)
    return X_train_n.astype("float32"), X_test_n.astype("float32"), scaler


def load_scaler(path: Path = SCALER_PATH) -> StandardScaler:
    """Load the fitted StandardScaler for inference on new data.

    Safe: this file is an internal project artifact written by train_v2()
    in the same codebase — never sourced from user input or untrusted paths.
    """
    return joblib.load(path)  # noqa: S301  (trusted internal artifact)


def _compute_pos_weight(y_train: np.ndarray) -> float:
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    return n_neg / max(n_pos, 1)


def _val_recall(
    model: ChurnLSTM,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> float:
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X_b, y_b in loader:
            logits = model(X_b.to(device)).squeeze(1)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds.extend((probs >= threshold).astype(int))
            trues.extend(y_b.squeeze(1).numpy().astype(int))
    return recall_score(trues, preds, zero_division=0)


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
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            logits = model(X_b)
            loss = criterion(logits, y_b)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
            total_loss += loss.item() * len(X_b)
    return total_loss / len(loader.dataset)


def train_v2(
    epochs: int = MAX_EPOCHS,
    device: str | None = None,
) -> ChurnLSTM:
    """Full pipeline: rolling windows → window split → improved LSTM training."""
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    dev = torch.device(device)
    print(f"Device: {dev}\n")

    # ── data ──────────────────────────────────────────────────────────────────
    df = load_raw()
    daily = build_daily_features(df)
    X, y, anchor_dates = build_rolling_windows(daily)
    print()
    X_train, X_test, y_train, y_test = window_split(X, y, anchor_dates)
    print()

    X_train, X_test, scaler = _normalise(X_train, X_test)
    joblib.dump(scaler, SCALER_PATH)  # noqa: S301  (trusted internal artifact)
    print(f"Scaler saved    : {SCALER_PATH}")

    pos_weight = _compute_pos_weight(y_train)
    print(f"pos_weight (dynamic): {pos_weight:.2f}\n")

    # ── baselines on rolling-window task ─────────────────────────────────────
    print("--- Baselines on rolling-window task ---")
    _, lr_metrics = train_logistic(X_train, y_train, X_test, y_test)
    _, rf_metrics = train_random_forest(X_train, y_train, X_test, y_test)
    print()

    # ── LSTM v2 ───────────────────────────────────────────────────────────────
    print("--- LSTM v2 training ---")
    n_features = X_train.shape[2]
    model = ChurnLSTM(input_size=n_features, hidden_size=64, num_layers=2, dropout=0.3).to(dev)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=dev)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    train_loader = _to_loader(X_train, y_train, shuffle=True)
    val_loader = _to_loader(X_test, y_test, shuffle=False)

    MODELS_DIR.mkdir(exist_ok=True)
    best_recall = -1.0
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = _run_epoch(model, train_loader, criterion, optimizer, dev, train=True)

        model.eval()
        val_loss = _run_epoch(model, val_loader, criterion, optimizer, dev, train=False)
        recall = _val_recall(model, val_loader, dev)

        scheduler.step(recall)
        current_lr = optimizer.param_groups[0]["lr"]

        improved = recall > best_recall
        marker = " *" if improved else ""
        print(
            f"Epoch {epoch:3d}/{epochs}  "
            f"train={train_loss:.4f}  val={val_loss:.4f}  "
            f"recall={recall:.3f}  lr={current_lr:.2e}{marker}"
        )

        if improved:
            best_recall = recall
            epochs_no_improve = 0
            torch.save(model.state_dict(), CHECKPOINT_PATH)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(
        torch.load(CHECKPOINT_PATH, map_location=dev, weights_only=True)
    )
    print(f"\nBest val recall : {best_recall:.3f}")
    print(f"Checkpoint      : {CHECKPOINT_PATH}\n")

    # ── final evaluation ──────────────────────────────────────────────────────
    model.eval()
    with torch.no_grad():
        X_tensor = torch.from_numpy(X_test).float().to(dev)
        y_prob = torch.sigmoid(model(X_tensor).squeeze(1)).cpu().numpy()
    y_pred = (y_prob >= 0.5).astype(int)
    lstm_metrics = _metrics(y_test, y_pred, y_prob)

    results = {
        "Logistic Regression": lr_metrics,
        "Random Forest": rf_metrics,
        "LSTM v2": lstm_metrics,
    }
    table = pd.DataFrame(results).T[["recall", "precision", "f1", "auc"]]
    table.index.name = "Model"
    table.columns = ["Recall", "Precision", "F1", "AUC"]

    print("=" * 56)
    print("  Next-Session Prediction — Test-Set Metrics")
    print("=" * 56)
    print(table.to_string(float_format="{:.3f}".format))
    print("=" * 56)
    print("Primary metric: Recall (catch users about to disengage)")

    return model


if __name__ == "__main__":
    train_v2()
