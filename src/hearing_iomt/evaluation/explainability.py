from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

OPAQUE_KEY = re.compile(r"^[0-9a-f]{64}$")


def permutation_importance_table(
    estimator,
    x: np.ndarray,
    y: np.ndarray,
    *,
    feature_names: Sequence[str],
    scoring: str = "f1_macro",
    n_repeats: int = 30,
    random_state: int = 20260910,
) -> pd.DataFrame:

    features = np.asarray(x, dtype=float)
    labels = np.asarray(y, dtype=int)
    if features.ndim != 2 or features.shape[1] != len(feature_names):
        raise ValueError("feature_names do not match x")
    if len(features) != len(labels) or n_repeats < 2:
        raise ValueError("invalid permutation-importance inputs")
    result = permutation_importance(
        estimator,
        features,
        labels,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    return pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
            "n_repeats": n_repeats,
            "scoring": scoring,
        }
    ).sort_values(["importance_mean", "feature"], ascending=[False, True])


def kernel_shap_long_table(
    predict_proba: Callable[[np.ndarray], np.ndarray],
    background: np.ndarray,
    cases: np.ndarray,
    *,
    feature_names: Sequence[str],
    class_names: Sequence[str],
    nsamples: int | str = "auto",
) -> pd.DataFrame:

    import shap

    background_array = np.asarray(background, dtype=float)
    case_array = np.asarray(cases, dtype=float)
    if background_array.ndim != 2 or case_array.ndim != 2:
        raise ValueError("background and cases must be two-dimensional")
    if background_array.shape[1] != len(feature_names) or case_array.shape[1] != len(feature_names):
        raise ValueError("feature_names do not match SHAP input")
    explainer = shap.KernelExplainer(predict_proba, background_array)
    raw = explainer.shap_values(case_array, nsamples=nsamples, silent=True)
    if isinstance(raw, list):
        values = np.stack([np.asarray(item) for item in raw], axis=-1)
    else:
        values = np.asarray(raw)
        if values.ndim == 2:
            values = values[:, :, None]
    expected = (len(case_array), len(feature_names), len(class_names))
    if values.shape != expected:
        raise ValueError(f"unexpected SHAP output shape {values.shape}; expected {expected}")
    rows: list[dict[str, object]] = []
    for case_index in range(len(case_array)):
        for feature_index, feature in enumerate(feature_names):
            for class_index, class_name in enumerate(class_names):
                rows.append(
                    {
                        "case_index": case_index,
                        "class_name": class_name,
                        "feature": feature,
                        "feature_value": float(case_array[case_index, feature_index]),
                        "shap_value": float(values[case_index, feature_index, class_index]),
                    }
                )
    return pd.DataFrame(rows)


def top_local_features(
    shap_table: pd.DataFrame,
    *,
    predicted_classes: Sequence[str],
    top_k: int = 5,
) -> pd.DataFrame:

    required = {"case_index", "class_name", "feature", "feature_value", "shap_value"}
    if missing := required - set(shap_table.columns):
        raise ValueError(f"SHAP table is missing columns: {sorted(missing)}")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    rows: list[pd.DataFrame] = []
    for case_index, predicted in enumerate(predicted_classes):
        part = shap_table[
            (shap_table["case_index"] == case_index) & (shap_table["class_name"] == predicted)
        ].copy()
        if part.empty:
            raise ValueError(f"no SHAP values for case {case_index} and class {predicted}")
        part["absolute_shap"] = part["shap_value"].abs()
        part = part.sort_values(["absolute_shap", "feature"], ascending=[False, True]).head(top_k)
        part["rank"] = np.arange(1, len(part) + 1)
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def audiologist_review_form(
    *,
    case_keys: Sequence[str],
    task: str,
    true_labels: Sequence[str],
    predicted_labels: Sequence[str],
    confidences: Sequence[float],
    top_features: pd.DataFrame,
) -> pd.DataFrame:

    lengths = {len(case_keys), len(true_labels), len(predicted_labels), len(confidences)}
    if len(lengths) != 1:
        raise ValueError("review-form inputs must be aligned")
    if any(not OPAQUE_KEY.fullmatch(str(value)) for value in case_keys):
        raise ValueError("case_keys must be opaque SHA-256 values")
    grouped = {
        int(case_index): "; ".join(
            f"{row.feature}={row.feature_value:.6g} (SHAP {row.shap_value:+.6g})"
            for row in part.sort_values("rank").itertuples()
        )
        for case_index, part in top_features.groupby("case_index", observed=True)
    }
    return pd.DataFrame(
        {
            "case_key": list(case_keys),
            "task": task,
            "reference_label": list(true_labels),
            "predicted_label": list(predicted_labels),
            "confidence": [float(value) for value in confidences],
            "top_feature_explanations": [grouped.get(index, "") for index in range(len(case_keys))],
            "clinically_meaningful_rating_1_to_5": "",
            "clinically_consistent_yes_no": "",
            "reviewer_comment": "",
            "audiologist_code": "",
            "reviewed_at": "",
        }
    )
