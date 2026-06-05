"""Model evaluation: side-by-side metrics table for all three models.

Runs the full pipeline, trains both baselines, loads the saved LSTM
checkpoint, and prints a comparison table of Recall, Precision, F1, and AUC.

Primary metric is Recall on the churn class — missing a churner costs more
than a false alarm. See PROJECT.md for the full decision rationale.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.baselines import MetricsDict, _flatten, _metrics
from src.baselines import train_logistic, train_random_forest
from src.data_loader import load_raw
from src.features import build_daily_features, build_sequences
from src.labels import generate_labels
from src.model import ChurnLSTM
from src.train_test_split import time_split

CHECKPOINT_PATH = Path(__file__).parent.parent / "models" / "lstm.pt"


def evaluate_lstm(
    X_test: np.ndarray,
    y_test: np.ndarray,
    checkpoint: Path = CHECKPOINT_PATH,
    device: str | None = None,
) -> MetricsDict:
    """Load the saved LSTM and compute test-set metrics.

    Args:
        X_test: Sequence array of shape (n_users, window, n_features).
        y_test: Label array of shape (n_users,).
        checkpoint: Path to models/lstm.pt.
        device: Torch device string. Auto-detected when None.

    Returns:
        Metrics dict with recall, precision, f1, auc.
    """
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    dev = torch.device(device)

    model = ChurnLSTM()
    model.load_state_dict(torch.load(checkpoint, map_location=dev, weights_only=True))
    model.to(dev)
    model.eval()

    with torch.no_grad():
        X_tensor = torch.from_numpy(X_test).float().to(dev)
        logits = model(X_tensor).squeeze(1)
        y_prob = torch.sigmoid(logits).cpu().numpy()

    y_pred = (y_prob >= 0.5).astype(int)
    return _metrics(y_test, y_pred, y_prob)


def run_evaluation() -> pd.DataFrame:
    """Run the full evaluation pipeline and return the metrics table.

    Returns:
        DataFrame with one row per model and columns for each metric.
    """
    # ── data ──────────────────────────────────────────────────────────────────
    df = load_raw()
    labels = generate_labels(df)
    daily = build_daily_features(df)
    X, y, user_ids = build_sequences(daily, labels)
    X_train, X_test, y_train, y_test = time_split(X, y)

    # ── baselines ─────────────────────────────────────────────────────────────
    _, lr_metrics = train_logistic(X_train, y_train, X_test, y_test)
    _, rf_metrics = train_random_forest(X_train, y_train, X_test, y_test)

    # ── LSTM ──────────────────────────────────────────────────────────────────
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"No checkpoint at {CHECKPOINT_PATH}. Run `python -m src.train` first."
        )
    lstm_metrics = evaluate_lstm(X_test, y_test)

    # ── table ─────────────────────────────────────────────────────────────────
    results = {
        "Logistic Regression": lr_metrics,
        "Random Forest": rf_metrics,
        "LSTM": lstm_metrics,
    }

    table = pd.DataFrame(results).T[["recall", "precision", "f1", "auc"]]
    table.index.name = "Model"
    table.columns = ["Recall", "Precision", "F1", "AUC"]

    print("\n" + "=" * 52)
    print("  Churn Prediction — Test-Set Metrics")
    print("=" * 52)
    print(table.to_string(float_format="{:.3f}".format))
    print("=" * 52)
    print("Primary metric: Recall (minimise missed churners)")

    return table


if __name__ == "__main__":
    run_evaluation()
