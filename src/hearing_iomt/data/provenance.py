from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataframe_sha256(frame: pd.DataFrame, *, include_index: bool = False) -> str:
    serialized = frame.to_csv(
        index=include_index,
        lineterminator="\n",
        na_rep="<NA>",
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def package_versions(names: Iterable[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "NOT_INSTALLED"
    return versions


@dataclass(frozen=True)
class RunProvenance:
    run_id: str
    command: str
    random_seeds: tuple[int, ...]
    split_sha256: str
    config_sha256: str
    source_sha256: Mapping[str, str]
    label_provenance: Mapping[str, Mapping[str, str]]
    package_versions: Mapping[str, str] = field(default_factory=dict)
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    platform: str = field(default_factory=platform.platform)

    def validate(self) -> None:
        if not self.run_id.strip() or not self.command.strip():
            raise ValueError("run_id and command are required")
        for name, value in {
            "split_sha256": self.split_sha256,
            "config_sha256": self.config_sha256,
        }.items():
            if len(value) != 64:
                raise ValueError(f"{name} must be a SHA-256 hex digest")
        if not self.source_sha256:
            raise ValueError("At least one source hash is required")
        if not self.label_provenance:
            raise ValueError("Label provenance must be supplied; it cannot be inferred")

    def to_json(self) -> str:
        self.validate()
        return json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True)
