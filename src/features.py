"""Feature engineering: daily aggregation and LSTM sequence construction.

Adapted for the 12-day dataset window:
  WINDOW_DAYS = 5  (lookback: days of history used as LSTM input)
  CHURN_DAYS  = 7  (horizon: label is computed over final 7 days)

X shape: (num_users, WINDOW_DAYS, 8)
y shape: (num_users,)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW_DAYS: int = 5
MIN_ACTIVE_DAYS: int = 3
_EPS: float = 1e-8

FEATURE_COLS: list[str] = [
    "daily_sessions",
    "mean_p_recall",
    "unique_words_practiced",
    "mean_delta",
    "accuracy_trend",
    "session_gap_days",
    "history_correct_ratio",
    "struggling_word_count",
]

# v2 adds three trajectory features that give the LSTM real sequential signal:
#   streak_length            — consecutive calendar days active (momentum)
#   days_since_first_session — calendar days from user's first session (lifecycle stage)
#   total_active_days_so_far — cumulative active-day count (engagement depth)
FEATURE_COLS_V2: list[str] = FEATURE_COLS + [
    "streak_length",
    "days_since_first_session",
    "total_active_days_so_far",
]


def build_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate word-level records into daily per-user feature rows.

    Args:
        df: Raw DataFrame from load_raw() with a 'date' column.

    Returns:
        DataFrame with one row per (user_id, date) and 8 feature columns.
    """
    aggs = (
        df.groupby(["user_id", "date"])
        .agg(
            daily_sessions=("p_recall", "count"),
            mean_p_recall=("p_recall", "mean"),
            unique_words_practiced=("lexeme_string", "nunique"),
            mean_delta=("delta", "mean"),
            struggling_word_count=("p_recall", lambda x: (x < 0.5).sum()),
            _history_correct=("history_correct", "sum"),
            _history_seen=("history_seen", "sum"),
        )
        .reset_index()
    )

    aggs["history_correct_ratio"] = aggs["_history_correct"] / (
        aggs["_history_seen"] + _EPS
    )
    aggs.drop(columns=["_history_correct", "_history_seen"], inplace=True)

    aggs.sort_values(["user_id", "date"], inplace=True)
    aggs.reset_index(drop=True, inplace=True)

    # Days since user's previous active day (0 on first day)
    aggs["session_gap_days"] = (
        aggs.groupby("user_id")["date"].diff().dt.days.fillna(0).astype("float32")
    )

    # Rolling 3-active-day delta of mean recall (proxy for improvement/decline trend)
    aggs["accuracy_trend"] = (
        aggs.groupby("user_id")["mean_p_recall"]
        .transform(lambda x: x.diff(3).fillna(0))
        .astype("float32")
    )

    # ── v2 trajectory features ────────────────────────────────────────────────

    # Consecutive calendar days active ending at each date (resets on any gap > 1d)
    def _streak(dates: pd.Series) -> pd.Series:
        consecutive = dates.diff().dt.days == 1
        group_id = (~consecutive).cumsum()
        return consecutive.groupby(group_id).cumsum().add(1).astype("float32")

    aggs["streak_length"] = aggs.groupby("user_id")["date"].transform(_streak)

    # Calendar days elapsed since the user's very first active day in the dataset
    first_date = aggs.groupby("user_id")["date"].transform("min")
    aggs["days_since_first_session"] = (
        (aggs["date"] - first_date).dt.days.astype("float32")
    )

    # Cumulative count of active days up to and including the current row
    aggs["total_active_days_so_far"] = (
        aggs.groupby("user_id").cumcount().add(1).astype("float32")
    )

    return aggs


def build_sequences(
    daily: pd.DataFrame,
    labels: pd.Series,
    window: int = WINDOW_DAYS,
    min_active_days: int = MIN_ACTIVE_DAYS,
) -> tuple[np.ndarray, np.ndarray, list]:
    """Build fixed-length (X, y) pairs for LSTM training.

    Each user's first `window` active days become one sample. Users with
    fewer than `min_active_days` are dropped. Sequences shorter than
    `window` are left-padded with zeros.

    Args:
        daily: Output of build_daily_features().
        labels: Output of generate_labels(), indexed by user_id.
        window: Number of timesteps per sequence.
        min_active_days: Minimum active days required to include a user.

    Returns:
        X: float32 array of shape (n_samples, window, n_features)
        y: int32 array of shape (n_samples,)
        user_ids: list of user_id values corresponding to each sample
    """
    n_features = len(FEATURE_COLS)
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    user_ids: list = []

    for user_id, group in daily.groupby("user_id"):
        if user_id not in labels.index:
            continue

        seq = group[FEATURE_COLS].values.astype("float32")

        if len(seq) < min_active_days:
            continue

        if len(seq) < window:
            pad = np.zeros((window - len(seq), n_features), dtype="float32")
            seq = np.vstack([pad, seq])
        else:
            seq = seq[:window]

        X_list.append(seq)
        y_list.append(int(labels[user_id]))
        user_ids.append(user_id)

    X = np.array(X_list, dtype="float32")
    y = np.array(y_list, dtype="int32")

    print(f"Sequences built : {len(X):,}")
    print(f"X shape         : {X.shape}")
    print(f"Churn rate      : {y.mean() * 100:.1f}%")

    return X, y, user_ids
