"""Train/test split utilities for both the churn pipeline and the rolling-window pipeline.

time_split    — stratified random split for the original churn task (Phase 4).
window_split  — window-level temporal split for the rolling-window task (train_v2).

The window-level split sorts all windows globally by anchor date and places the
earliest (1 - test_ratio) fraction in train and the latest test_ratio in test.
This is a true temporal holdout: the model never sees future windows during training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TEST_RATIO: float = 0.2
RANDOM_STATE: int = 42


def time_split(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = TEST_RATIO,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split sequences into train and test using stratified random sampling.

    Stratification preserves the churn rate (~7%) in both splits, which is
    necessary given the 13:1 class imbalance.

    Args:
        X: Sequence array of shape (n_users, window, n_features).
        y: Label array of shape (n_users,).
        test_ratio: Fraction of users to hold out as test (default 0.2).
        random_state: Seed for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test — all numpy arrays.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_ratio,
        stratify=y,
        random_state=random_state,
    )

    _report(y_train, y_test)

    return X_train, X_test, y_train, y_test


def window_split(
    X: np.ndarray,
    y: np.ndarray,
    anchor_dates: pd.Series,
    test_ratio: float = TEST_RATIO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Temporal split for rolling windows, ordered by anchor date.

    All windows are sorted globally by their anchor date (last active day in
    window). The earliest (1 - test_ratio) fraction goes to train; the latest
    test_ratio goes to test. The same user can appear in both sets with
    different windows, which is intentional — early behaviour predicts later.

    Args:
        X: Window array of shape (n_windows, window_size, n_features).
        y: Label array of shape (n_windows,).
        anchor_dates: Series of window end-dates aligned with X/y rows.
        test_ratio: Fraction of windows to hold out as test.

    Returns:
        X_train, X_test, y_train, y_test — all numpy arrays.
    """
    sorted_idx = anchor_dates.sort_values().index.to_numpy()
    n_test = max(1, int(len(sorted_idx) * test_ratio))
    train_idx = sorted_idx[:-n_test]
    test_idx = sorted_idx[-n_test:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    _report(y_train, y_test, label="return rate")
    return X_train, X_test, y_train, y_test


def _report(y_train: np.ndarray, y_test: np.ndarray, label: str = "churn") -> None:
    n_tr, n_te = len(y_train), len(y_test)
    cr_tr = y_train.mean() * 100
    cr_te = y_test.mean() * 100
    print(f"Train : {n_tr:,} windows  |  {label} {cr_tr:.1f}%")
    print(f"Test  : {n_te:,} windows  |  {label} {cr_te:.1f}%")
    print(f"Split : {n_tr / (n_tr + n_te) * 100:.0f}/{n_te / (n_tr + n_te) * 100:.0f}")
