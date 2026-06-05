"""Generate binary churn labels per user.

Churn definition (adapted for the 12-day dataset window):
  A user is churned=1 if their last active day is more than CHURN_DAYS
  before the dataset end date — i.e., they stopped practicing in the
  final CHURN_DAYS of the observable window.

The original 21-day definition is vacuous here because the dataset only
spans 12 days. A 7-day threshold gives ~30% positive class, which is
workable for binary classification.
"""

import pandas as pd

CHURN_DAYS: int = 7


def generate_labels(df: pd.DataFrame, churn_days: int = CHURN_DAYS) -> pd.Series:
    """Compute a binary churn label for every user in df.

    Args:
        df: Raw or daily-aggregated DataFrame with 'user_id' and 'date' columns.
        churn_days: Gap threshold (days before dataset end) that defines churn.

    Returns:
        Series indexed by user_id, values 0 or 1, named 'churn'.
    """
    dataset_end = df["date"].max()
    label_cutoff = dataset_end - pd.Timedelta(days=churn_days)

    last_session = df.groupby("user_id")["date"].max()
    labels = (last_session <= label_cutoff).astype(int).rename("churn")

    n_churned = labels.sum()
    n_total = len(labels)
    print(
        f"Label cutoff : {label_cutoff.date()}  (dataset end: {dataset_end.date()})"
    )
    print(
        f"Churned      : {n_churned:,} / {n_total:,} = {n_churned / n_total * 100:.1f}%"
    )
    if n_churned > 0:
        print(
            f"Imbalance    : {(n_total - n_churned) / n_churned:.1f}:1  "
            f"(note: after filtering users with <3 active days in build_sequences, "
            f"expect ~13:1)"
        )

    return labels
