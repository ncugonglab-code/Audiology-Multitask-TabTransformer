from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


class UnknownLabelError(ValueError):
    pass


class MissingLabelProvenanceError(ValueError):
    pass


_PLACEHOLDERS = {"", "unknown", "tbd", "todo", "required", "not provided", "none"}
_MISSING_STRINGS = {"", "na", "n/a", "nan", "none", "null", "unclassified"}


@dataclass(frozen=True)
class LabelProvenance:

    assignment_method: str
    responsible_role: str
    criteria_reference: str
    verification_method: str
    version: str

    def validate(self) -> None:

        missing: list[str] = []
        for field_name in ("assignment_method", "responsible_role"):
            value = getattr(self, field_name)
            normalized = str(value).strip().casefold()
            if normalized in _PLACEHOLDERS:
                missing.append(field_name)
        if missing:
            raise MissingLabelProvenanceError(
                "Label provenance is incomplete: " + ", ".join(sorted(missing))
            )


@dataclass(frozen=True)
class LabelAudit:
    raw_value: Any
    canonical_value: str | None
    status: str
    rule: str


@dataclass(frozen=True)
class LabelContract:

    name: str
    classes: tuple[str, ...]
    aliases: Mapping[str, str]
    missing_strings: frozenset[str] = frozenset(_MISSING_STRINGS)

    def __post_init__(self) -> None:
        if not self.classes or len(set(self.classes)) != len(self.classes):
            raise ValueError(f"{self.name}: classes must be non-empty and unique")
        unknown_targets = set(self.aliases.values()) - set(self.classes)
        if unknown_targets:
            raise ValueError(
                f"{self.name}: aliases target undeclared classes {sorted(unknown_targets)}"
            )

    @staticmethod
    def _key(value: Any) -> str:
        return str(value).strip().casefold()

    def normalize(
        self,
        value: Any,
        *,
        provenance: LabelProvenance,
    ) -> LabelAudit:
        provenance.validate()
        if pd.isna(value) or self._key(value) in self.missing_strings:
            return LabelAudit(value, None, "missing", "missing_or_unclassified")

        raw = str(value).strip()
        key = raw.casefold()
        alias_map = {self._key(k): v for k, v in self.aliases.items()}
        class_map = {self._key(k): k for k in self.classes}
        if key in class_map:
            canonical = class_map[key]
            return LabelAudit(value, canonical, "unchanged", "canonical_value")
        if key in alias_map:
            canonical = alias_map[key]
            return LabelAudit(value, canonical, "mapped", f"alias:{raw}->{canonical}")
        raise UnknownLabelError(
            f"{self.name}: unapproved label {value!r}; add an audited mapping first"
        )

    def normalize_series(
        self,
        values: Iterable[Any],
        *,
        provenance: LabelProvenance,
    ) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
        audits = [self.normalize(value, provenance=provenance) for value in values]
        canonical = pd.Series([item.canonical_value for item in audits], dtype="string")
        observed = canonical.notna()
        audit_frame = pd.DataFrame([asdict(item) for item in audits])
        return canonical, observed, audit_frame


TYMPANOGRAM_CONTRACT = LabelContract(
    name="tympanogram_type",
    classes=("A", "B", "C"),
    aliases={
        "AS": "A",
        "AD": "A",
        "Type A": "A",
        "Type AS": "A",
        "Type AD": "A",
        "Type B": "B",
        "Type C": "C",
    },
)

HEARING_TYPE_CONTRACT = LabelContract(
    name="hearing_loss_type",
    classes=("WNL", "CHL", "SNHL", "MHL"),
    aliases={
        "Normal": "WNL",
        "Conductive": "CHL",
        "Sensorineural": "SNHL",
        "Mixed": "MHL",
    },
)

WHO_DEGREE_CONTRACT = LabelContract(
    name="who_degree",
    classes=(
        "Normal hearing",
        "Mild hearing loss",
        "Moderate hearing loss",
        "Moderately severe hearing loss",
        "Severe hearing loss",
        "Profound hearing loss",
        "Complete or total hearing loss",
    ),
    aliases={},
)

ASHA_DEGREE_CONTRACT = LabelContract(
    name="asha_degree",
    classes=(
        "Normal",
        "Slight",
        "Mild",
        "Moderate",
        "Moderately Severe",
        "Severe",
        "Profound",
    ),
    aliases={},
)
