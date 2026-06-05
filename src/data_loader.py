"""Load and parse the raw Duolingo learning traces CSV."""

from pathlib import Path

import pandas as pd

RAW_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "settles.acl16.learning_traces.13m.csv"

DTYPES = {
    "p_recall": "float32",
    "timestamp": "int64",
    "delta": "int64",
    "user_id": "category",
    "learning_language": "category",
    "ui_language": "category",
    "lexeme_id": "object",
    "lexeme_string": "object",
    "history_seen": "int32",
    "history_correct": "int32",
    "session_seen": "int16",
    "session_correct": "int16",
}


def load_raw(path: Path = RAW_CSV, nrows: int | None = None) -> pd.DataFrame:
    """Load the raw CSV, parse timestamps, and sort by user and time.

    Args:
        path: Path to the CSV file.
        nrows: If set, load only the first N rows (useful for quick iteration).

    Returns:
        DataFrame sorted by (user_id, timestamp), with a parsed datetime column.
    """
    df = pd.read_csv(path, dtype=DTYPES, nrows=nrows)
    df["date"] = pd.to_datetime(df["timestamp"], unit="s").dt.normalize()
    df.sort_values(["user_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df
