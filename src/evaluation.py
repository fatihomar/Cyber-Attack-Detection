"""Imbalance-aware binary classification metrics and probability extraction utilities.

Extracted verbatim from `notebooks/COMMON_PIPELINE.ipynb` Section 12
(`cp000079`–`cp000082`).
"""

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

POSITIVE_CLASS: int = 1
CLASS_LABELS: Tuple[int, int] = (0, 1)

SCALAR_METRIC_NAMES: Tuple[str, ...] = (
    "Accuracy",
    "Precision (Attack)",
    "Recall (Attack)",
    "F1 (Attack)",
    "F1-macro",
    "Balanced Accuracy",
    "MCC",
    "ROC-AUC",
    "Average Precision",
)


def extract_positive_proba(
    estimator: Any,
    X: Any,
    pos_label: int = POSITIVE_CLASS,
) -> np.ndarray:
    """Extract 1D positive-class probabilities strictly via estimator.predict_proba."""
    if not hasattr(estimator, "predict_proba"):
        raise TypeError(
            f"{type(estimator).__name__} does not implement predict_proba(); "
            "cannot use hard binary predictions for ROC-AUC or Average Precision."
        )
    if not hasattr(estimator, "classes_"):
        raise ValueError(
            f"{type(estimator).__name__} has no classes_ attribute; fit the estimator first."
        )

    classes = list(estimator.classes_)
    if pos_label not in classes:
        raise ValueError(
            f"Positive class {pos_label!r} not found in estimator.classes_={classes}."
        )

    proba_matrix = np.asarray(estimator.predict_proba(X), dtype=np.float64)
    if proba_matrix.ndim != 2 or proba_matrix.shape[1] != len(classes):
        raise ValueError(
            f"Expected 2D predict_proba output with {len(classes)} columns, "
            f"got shape {proba_matrix.shape}."
        )
    if proba_matrix.shape[0] == 0:
        raise ValueError("Predicted probabilities must not be empty.")

    y_proba = proba_matrix[:, classes.index(pos_label)]
    if not np.all(np.isfinite(y_proba)):
        raise ValueError("Predicted probabilities contain NaN or Inf values.")
    if np.any((y_proba < -1e-12) | (y_proba > 1.0 + 1e-12)):
        raise ValueError("Predicted probabilities must lie within [0.0, 1.0].")
    return np.clip(y_proba, 0.0, 1.0)


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_proba: Any,
    pos_label: int = POSITIVE_CLASS,
) -> Dict[str, Any]:
    """Compute the 9 imbalanced-safe scalar metrics plus the 2x2 Confusion Matrix."""
    if pos_label != POSITIVE_CLASS:
        raise ValueError(
            f"Expected pos_label={POSITIVE_CLASS} (Attack), got {pos_label!r}."
        )
    if y_proba is y_pred:
        raise TypeError(
            "y_proba must come from predict_proba(), not y_pred."
        )

    y_proba_raw = np.asarray(y_proba)
    if not np.issubdtype(y_proba_raw.dtype, np.floating):
        raise TypeError(
            f"y_proba must be a floating-point probability array from predict_proba(), "
            f"got dtype {y_proba_raw.dtype}."
        )

    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    y_proba_arr = y_proba_raw.astype(np.float64, copy=False)

    if y_true_arr.ndim != 1 or y_pred_arr.ndim != 1 or y_proba_arr.ndim != 1:
        raise ValueError(
            f"Expected 1D arrays; got shapes y_true={y_true_arr.shape}, "
            f"y_pred={y_pred_arr.shape}, y_proba={y_proba_arr.shape}."
        )
    if len(y_true_arr) == 0:
        raise ValueError("Input arrays must not be empty.")
    if not (len(y_true_arr) == len(y_pred_arr) == len(y_proba_arr)):
        raise ValueError(
            f"Length mismatch: y_true={len(y_true_arr)}, "
            f"y_pred={len(y_pred_arr)}, y_proba={len(y_proba_arr)}."
        )
    if not np.all(np.isfinite(y_proba_arr)):
        raise ValueError("y_proba contains NaN or Inf values.")
    if np.any((y_proba_arr < -1e-12) | (y_proba_arr > 1.0 + 1e-12)):
        raise ValueError("y_proba values must lie within [0.0, 1.0].")
    y_proba_arr = np.clip(y_proba_arr, 0.0, 1.0)

    allowed_labels = set(CLASS_LABELS)
    true_labels = set(np.unique(y_true_arr).tolist())
    pred_labels = set(np.unique(y_pred_arr).tolist())
    if not true_labels.issubset(allowed_labels):
        invalid_true = sorted(true_labels - allowed_labels, key=repr)
        raise ValueError(
            f"y_true contains invalid labels: {invalid_true}. "
            f"Expected subset of {list(CLASS_LABELS)}."
        )
    if not pred_labels.issubset(allowed_labels):
        invalid_pred = sorted(pred_labels - allowed_labels, key=repr)
        raise ValueError(
            f"y_pred contains invalid labels: {invalid_pred}. "
            f"Expected subset of {list(CLASS_LABELS)}."
        )
    if true_labels != allowed_labels:
        missing = sorted(allowed_labels - true_labels)
        raise ValueError(
            f"y_true is missing class(es) {missing}; both classes {list(CLASS_LABELS)} "
            "are required to compute ROC-AUC."
        )

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(CLASS_LABELS))
    return {
        "Accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "Precision (Attack)": float(
            precision_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)
        ),
        "Recall (Attack)": float(
            recall_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)
        ),
        "F1 (Attack)": float(
            f1_score(y_true_arr, y_pred_arr, pos_label=pos_label, zero_division=0)
        ),
        "F1-macro": float(
            f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)
        ),
        "Balanced Accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "MCC": float(matthews_corrcoef(y_true_arr, y_pred_arr)),
        "ROC-AUC": float(roc_auc_score(y_true_arr, y_proba_arr)),
        "Average Precision": float(
            average_precision_score(y_true_arr, y_proba_arr, pos_label=pos_label)
        ),
        "Confusion Matrix": cm,
    }


__all__ = [
    "POSITIVE_CLASS",
    "CLASS_LABELS",
    "SCALAR_METRIC_NAMES",
    "extract_positive_proba",
    "compute_classification_metrics",
]
