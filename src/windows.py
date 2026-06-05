"""Rolling-window next-session prediction dataset builder.

Replaces the churn framing (labels.py + fixed first-5-days in features.py)
with sliding windows that have no label/feature temporal overlap:

  Input : `window_size` consecutive active days of daily features
  Label : 1 if user has ANY session in the next `horizon_days` calendar days
  Anchor: date of the last active day in the window (used for time-based split)

This eliminates leakage in two ways:
  1. The label horizon is strictly after the feature window — no overlap.
  2. Multiple windows per user enable a true window-level temporal split
     (early windows → train, late windows → test).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import FEATURE_COLS_V2 as FEATURE_COLS

WINDOW_SIZE: int = 3
HORIZON_DAYS: int = 3


def build_rolling_windows(
    daily: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    horizon_days: int = HORIZON_DAYS,
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Build (X, y, anchor_dates) from rolling windows over user activity.

    Args:
        daily: Output of build_daily_features(), one row per (user_id, date).
        window_size: Number of consecutive active days per input window.
        horizon_days: Calendar days ahead to check for return activity.

    Returns:
        X            : float32 array (n_windows, window_size, n_features)
        y            : int32 array   (n_windows,)  — 1 = returned within horizon
        anchor_dates : Series of window end-dates  (for window_split)
    """
    active_set: set[tuple] = set(zip(daily["user_id"], daily["date"]))
    dataset_end: pd.Timestamp = daily["date"].max()

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    anchor_list: list[pd.Timestamp] = []

    for user_id, group in daily.groupby("user_id"):
        rows = group.sort_values("date").reset_index(drop=True)
        n = len(rows)

        if n < window_size:
            continue

        for i in range(n - window_size + 1):
            window = rows.iloc[i : i + window_size]
            last_date: pd.Timestamp = window["date"].iloc[-1]

            # Drop censored windows: horizon extends past observable data.
            # These would be forced-negative by dataset truncation, not behavior.
            if last_date + pd.Timedelta(days=horizon_days) > dataset_end:
                continue

            returned = any(
                (user_id, last_date + pd.Timedelta(days=d)) in active_set
                for d in range(1, horizon_days + 1)
            )

            X_list.append(window[FEATURE_COLS].values.astype("float32"))
            y_list.append(int(returned))
            anchor_list.append(last_date)

    X = np.array(X_list, dtype="float32")
    y = np.array(y_list, dtype="int32")
    anchor_dates = pd.Series(anchor_list, name="anchor_date").reset_index(drop=True)

    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    print(f"Windows built   : {len(X):,}")
    print(f"X shape         : {X.shape}")
    print(f"Return rate     : {y.mean() * 100:.1f}%  (returned within {horizon_days}d)")
    print(f"Imbalance       : {n_neg / max(n_pos, 1):.2f}:1  (neg:pos)")

    return X, y, anchor_dates
