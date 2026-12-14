from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass


class LockedTestSetError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainingContract:
    split_sha256: str
    tuning_split: str = "validation"
    evaluation_split: str = "test"

    def __post_init__(self) -> None:
        if len(self.split_sha256) != 64:
            raise ValueError("split_sha256 must be a SHA-256 hex digest")
        if self.tuning_split != "validation" or self.evaluation_split != "test":
            raise ValueError("Tuning must use validation and final evaluation must use test")

    def require_tuning_split(self, requested_split: str) -> None:
        if requested_split == self.evaluation_split:
            raise LockedTestSetError("The test set is locked during tuning")
        if requested_split != self.tuning_split:
            raise ValueError(f"Tuning requires {self.tuning_split!r}, got {requested_split!r}")


def assert_identical_split_hashes(split_hashes: Iterable[str]) -> str:
    unique = set(split_hashes)
    if len(unique) != 1:
        raise ValueError(f"Models used different patient splits: {sorted(unique)}")
    value = next(iter(unique))
    if len(value) != 64:
        raise ValueError("Invalid split hash")
    return value
