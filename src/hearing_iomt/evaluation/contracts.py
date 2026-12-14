from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


class DatasetLeakageError(ValueError):
    pass


@dataclass(frozen=True)
class CrossDatasetContract:
    source_datasets: frozenset[str]
    target_datasets: frozenset[str]
    fit_datasets: frozenset[str]
    tune_datasets: frozenset[str]

    def validate(self) -> None:
        if not self.source_datasets or not self.target_datasets:
            raise ValueError("Source and target datasets are required")
        if self.source_datasets & self.target_datasets:
            raise DatasetLeakageError("Source and external target must be disjoint")
        if not self.fit_datasets <= self.source_datasets:
            raise DatasetLeakageError("Model fitting used a non-source dataset")
        if not self.tune_datasets <= self.source_datasets:
            raise DatasetLeakageError("Hyperparameter tuning used the target dataset")
        if self.target_datasets & (self.fit_datasets | self.tune_datasets):
            raise DatasetLeakageError("External target data influenced model selection")


@dataclass(frozen=True)
class AblationSpec:
    name: str
    feature_groups: frozenset[str]
    attention_enabled: bool
    joint_mtl: bool
    split_sha256: str

    def validate(self, allowed_feature_groups: Iterable[str]) -> None:
        if not self.name.strip() or not self.feature_groups:
            raise ValueError("Ablation name and at least one feature group are required")
        unknown = self.feature_groups - set(allowed_feature_groups)
        if unknown:
            raise ValueError(f"Unknown feature groups: {sorted(unknown)}")
        if len(self.split_sha256) != 64:
            raise ValueError("Ablation requires a valid fixed split hash")


def validate_ablation_suite(
    specs: Iterable[AblationSpec],
    *,
    allowed_feature_groups: Iterable[str],
    required_names: Iterable[str],
) -> None:
    suite = list(specs)
    if len({spec.name for spec in suite}) != len(suite):
        raise ValueError("Ablation names must be unique")
    for spec in suite:
        spec.validate(allowed_feature_groups)
    missing = set(required_names) - {spec.name for spec in suite}
    if missing:
        raise ValueError(f"Required ablations are missing: {sorted(missing)}")
    hashes = {spec.split_sha256 for spec in suite}
    if len(hashes) != 1:
        raise ValueError("Every ablation must use the same patient split")
