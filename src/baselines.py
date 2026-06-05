"""Baseline classifiers: Logistic Regression and Random Forest.

Both models receive flattened sequences (n_users, window * n_features) since
sklearn estimators expect 2-D input. class_weight='balanced' compensates for
the 13:1 churn imbalance without requiring manual weight calculation.

Results are returned as a dict for later comparison with the LSTM in
src/evaluate.py.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MetricsDict = dict[str, float]


def _flatten(X: np.ndarray) -> np.ndarray:
    """Reshape (n, window, features) → (n, window * features)."""
    return X.reshape(len(X), -1)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> MetricsDict:
    return {
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob),
    }


def train_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[Pipeline, MetricsDict]:
    """Train a Logistic Regression baseline.

    StandardScaler is applied inside a Pipeline to prevent data leakage.

    Args:
        X_train, y_train: Training sequences and labels.
        X_test, y_test: Evaluation sequences and labels.

    Returns:
        Fitted Pipeline and a metrics dict with recall, precision, f1, auc.
    """
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )),
    ])

    pipe.fit(_flatten(X_train), y_train)
    y_pred = pipe.predict(_flatten(X_test))
    y_prob = pipe.predict_proba(_flatten(X_test))[:, 1]

    metrics = _metrics(y_test, y_pred, y_prob)
    _report("Logistic Regression", metrics)
    return pipe, metrics


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_estimators: int = 200,
) -> tuple[RandomForestClassifier, MetricsDict]:
    """Train a Random Forest baseline.

    Args:
        X_train, y_train: Training sequences and labels.
        X_test, y_test: Evaluation sequences and labels.
        n_estimators: Number of trees (default 200).

    Returns:
        Fitted RandomForestClassifier and a metrics dict.
    """
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    clf.fit(_flatten(X_train), y_train)
    y_pred = clf.predict(_flatten(X_test))
    y_prob = clf.predict_proba(_flatten(X_test))[:, 1]

    metrics = _metrics(y_test, y_pred, y_prob)
    _report("Random Forest", metrics)
    return clf, metrics


def _report(name: str, m: MetricsDict) -> None:
    print(f"\n{name}")
    print(f"  Recall    : {m['recall']:.3f}")
    print(f"  Precision : {m['precision']:.3f}")
    print(f"  F1        : {m['f1']:.3f}")
    print(f"  AUC       : {m['auc']:.3f}")
