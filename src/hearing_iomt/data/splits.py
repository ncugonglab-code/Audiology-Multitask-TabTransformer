from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import pandas as pd


class PatientLeakageError(ValueError):
    pass


@dataclass(frozen=True)
class PatientSplitResult:
    manifest: pd.DataFrame
    audit: pd.DataFrame
    sha256: str


def split_manifest_sha256(
    manifest: pd.DataFrame,
    *,
    patient_column: str = "patient_key",
    split_column: str = "split",
) -> str:
    pairs = (
        manifest[[patient_column, split_column]]
        .drop_duplicates()
        .sort_values([patient_column, split_column])
    )
    return sha256(pairs.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def audit_patient_overlap(
    manifest: pd.DataFrame,
    *,
    patient_column: str = "patient_key",
    split_column: str = "split",
) -> pd.DataFrame:
    required = {patient_column, split_column}
    if missing := required - set(manifest.columns):
        raise ValueError(f"Split manifest is missing columns: {sorted(missing)}")
    split_sets = {
        name: set(part[patient_column].astype(str))
        for name, part in manifest.groupby(split_column, observed=True)
    }
    expected = {"train", "validation", "test"}
    if set(split_sets) != expected:
        raise ValueError(f"Expected splits {sorted(expected)}, got {sorted(split_sets)}")

    rows: list[dict[str, object]] = []
    names = ["train", "validation", "test"]
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = split_sets[left] & split_sets[right]
            rows.append(
                {
                    "left_split": left,
                    "right_split": right,
                    "overlap_count": len(overlap),
                }
            )
            if overlap:
                raise PatientLeakageError(
                    f"Patient overlap between {left} and {right}: {len(overlap)}"
                )
    return pd.DataFrame(rows)


def _group_class_matrix(
    frame: pd.DataFrame,
    patient_column: str,
    stratify_columns: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    patients = np.asarray(sorted(frame[patient_column].astype(str).unique()))
    patient_to_index = {patient: index for index, patient in enumerate(patients)}
    patient_values = frame[patient_column].astype(str)
    features: list[np.ndarray] = []
    for column in stratify_columns:
        if column not in frame.columns:
            raise ValueError(f"Missing stratification column: {column}")
        nonmissing = frame[column].dropna().astype(str)
        for class_name in sorted(nonmissing.unique()):
            vector = np.zeros(len(patients), dtype=float)
            class_patients = patient_values[
                frame[column].astype("string").fillna("<missing>") == class_name
            ].unique()
            for patient in class_patients:
                vector[patient_to_index[patient]] = 1.0
            features.append(vector)
    matrix = np.column_stack(features) if features else np.empty((len(patients), 0))
    return patients, matrix


def _split_score(
    group_matrix: np.ndarray,
    assignments: np.ndarray,
    fractions: np.ndarray,
) -> float:
    score = 0.0
    total = group_matrix.sum(axis=0)
    total[total == 0] = 1.0
    for split_index, fraction in enumerate(fractions):
        selected = assignments == split_index
        score += abs(selected.mean() - fraction) * 10.0
        if group_matrix.shape[1]:
            prevalence = group_matrix[selected].sum(axis=0) / total
            score += float(np.mean(np.abs(prevalence - fraction)))
            eligible = total >= len(fractions)
            score += float(((group_matrix[selected].sum(axis=0) == 0) & eligible).sum()) * 100.0
    return score


def _allocate_group_counts(patient_count: int, fractions: np.ndarray) -> np.ndarray:

    if patient_count < len(fractions):
        raise ValueError(f"At least {len(fractions)} patients are required for non-empty splits")
    desired = fractions * patient_count
    counts = np.maximum(np.floor(desired).astype(int), 1)
    while counts.sum() > patient_count:
        removable = np.flatnonzero(counts > 1)
        if not len(removable):
            raise ValueError("Unable to allocate non-empty patient splits")
        over_allocation = counts[removable] - desired[removable]
        index = removable[int(np.argmax(over_allocation))]
        counts[index] -= 1
    while counts.sum() < patient_count:
        under_allocation = desired - counts
        index = int(np.argmax(under_allocation))
        counts[index] += 1
    return counts


def patient_level_split(
    frame: pd.DataFrame,
    *,
    patient_column: str = "patient_key",
    stratify_columns: Iterable[str] = (),
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    random_state: int = 20260910,
    candidate_count: int = 512,
) -> PatientSplitResult:

    fractions = np.asarray([train_fraction, validation_fraction, test_fraction], dtype=float)
    if not np.isclose(fractions.sum(), 1.0) or np.any(fractions <= 0):
        raise ValueError("Split fractions must be positive and sum to one")
    if patient_column not in frame.columns or frame[patient_column].isna().any():
        raise ValueError("A complete patient key is required before splitting")
    if candidate_count < 1:
        raise ValueError("candidate_count must be positive")

    patients, class_matrix = _group_class_matrix(frame, patient_column, tuple(stratify_columns))
    if len(patients) < 3:
        raise ValueError("At least three patients are required")

    counts = _allocate_group_counts(len(patients), fractions)
    rng = np.random.default_rng(random_state)
    best_assignment: np.ndarray | None = None
    best_score = float("inf")
    for _ in range(candidate_count):
        order = rng.permutation(len(patients))
        assignment = np.empty(len(patients), dtype=int)
        start = 0
        for split_index, count in enumerate(counts):
            assignment[order[start : start + count]] = split_index
            start += count
        score = _split_score(class_matrix, assignment, fractions)
        if score < best_score:
            best_score = score
            best_assignment = assignment.copy()

    assert best_assignment is not None
    name_map = np.asarray(["train", "validation", "test"])
    patient_assignment = dict(zip(patients, name_map[best_assignment], strict=True))
    manifest = frame.copy()
    manifest[patient_column] = manifest[patient_column].astype(str)
    manifest["split"] = manifest[patient_column].map(patient_assignment)
    audit = audit_patient_overlap(manifest, patient_column=patient_column)
    return PatientSplitResult(
        manifest=manifest,
        audit=audit,
        sha256=split_manifest_sha256(manifest, patient_column=patient_column),
    )
