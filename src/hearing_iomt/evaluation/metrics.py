from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


@dataclass(frozen=True)
class MulticlassEvaluation:
    overall: pd.DataFrame
    per_class: pd.DataFrame
    confusion_matrix: np.ndarray


def _as_index(values: Sequence[int] | np.ndarray, class_count: int) -> np.ndarray:
    array = np.asarray(values, dtype=int)
    if array.ndim != 1:
        raise ValueError("Labels must be one-dimensional")
    if len(array) and (array.min() < 0 or array.max() >= class_count):
        raise ValueError("Label index is outside the declared class contract")
    return array


def evaluate_multiclass(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_probability: np.ndarray,
    *,
    class_names: Sequence[str],
) -> MulticlassEvaluation:

    classes = tuple(class_names)
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("class_names must contain at least two unique values")
    true = _as_index(y_true, len(classes))
    pred = _as_index(y_pred, len(classes))
    probability = np.asarray(y_probability, dtype=float)
    if len(true) != len(pred) or probability.shape != (len(true), len(classes)):
        raise ValueError("Prediction arrays are not shape-compatible")
    if not np.isfinite(probability).all():
        raise ValueError("Probabilities must be finite")

    labels = np.arange(len(classes))
    matrix = confusion_matrix(true, pred, labels=labels)
    precision, recall, per_f1, support = precision_recall_fscore_support(
        true, pred, labels=labels, zero_division=0
    )
    total = matrix.sum()
    rows: list[dict[str, object]] = []
    auc_values: list[float] = []
    for index, name in enumerate(classes):
        true_positive = matrix[index, index]
        false_negative = matrix[index, :].sum() - true_positive
        false_positive = matrix[:, index].sum() - true_positive
        true_negative = total - true_positive - false_negative - false_positive
        denominator = true_negative + false_positive
        specificity = true_negative / denominator if denominator else float("nan")
        binary_true = (true == index).astype(int)
        if binary_true.min() == binary_true.max():
            auc_value = float("nan")
        else:
            auc_value = float(roc_auc_score(binary_true, probability[:, index]))
        auc_values.append(auc_value)
        rows.append(
            {
                "class_index": index,
                "class_name": name,
                "sensitivity": float(recall[index]),
                "recall": float(recall[index]),
                "specificity": float(specificity),
                "precision": float(precision[index]),
                "f1": float(per_f1[index]),
                "auc_ovr": auc_value,
                "support": int(support[index]),
            }
        )
    observed_class_mask = support > 0
    balanced_accuracy = (
        float(np.mean(recall[observed_class_mask]))
        if observed_class_mask.any()
        else float("nan")
    )
    overall = pd.DataFrame(
        [
            {
                "accuracy": float(accuracy_score(true, pred)),
                "balanced_accuracy": balanced_accuracy,
                "macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
                "weighted_f1": float(f1_score(true, pred, average="weighted", zero_division=0)),
                "macro_auc_ovr": float(np.nanmean(auc_values))
                if np.isfinite(auc_values).any()
                else float("nan"),
                "sample_count": len(true),
            }
        ]
    )
    return MulticlassEvaluation(
        overall=overall,
        per_class=pd.DataFrame(rows),
        confusion_matrix=matrix,
    )
