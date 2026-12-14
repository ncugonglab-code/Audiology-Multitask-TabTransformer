from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

AIR_BONE_GAP_PAIRS: Mapping[str, tuple[str, str]] = {
    f"{side}_ABG_{frequency}Hz": (
        f"{side}_{frequency}Hz",
        f"bc_{side}_{frequency}Hz",
    )
    for side in ("right", "left")
    for frequency in (500, 1000, 2000, 4000)
}


class FeatureDerivationError(ValueError):
    pass


def derive_air_bone_gap_features(
    frame: pd.DataFrame,
    *,
    overwrite: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:

    required = {column for pair in AIR_BONE_GAP_PAIRS.values() for column in pair}
    if missing := required - set(frame.columns):
        raise FeatureDerivationError(f"ABG source columns are missing: {sorted(missing)}")
    existing = set(AIR_BONE_GAP_PAIRS) & set(frame.columns)
    if existing and not overwrite:
        raise FeatureDerivationError(
            "ABG output columns already exist; pass overwrite=True only for an audited rebuild: "
            + ", ".join(sorted(existing))
        )

    output = frame.copy()
    rows: list[dict[str, Any]] = []
    for target, (air_column, bone_column) in AIR_BONE_GAP_PAIRS.items():
        air_raw = output[air_column]
        bone_raw = output[bone_column]
        air = pd.to_numeric(air_raw, errors="coerce")
        bone = pd.to_numeric(bone_raw, errors="coerce")
        invalid_air = air_raw.notna() & air.isna()
        invalid_bone = bone_raw.notna() & bone.isna()
        output[target] = air - bone
        rows.append(
            {
                "feature": target,
                "formula": f"{air_column} - {bone_column}",
                "observed_rows": int(output[target].notna().sum()),
                "missing_rows": int(output[target].isna().sum()),
                "non_numeric_air_rows": int(invalid_air.sum()),
                "non_numeric_bone_rows": int(invalid_bone.sum()),
                "clipping_applied": False,
                "imputation_applied": False,
            }
        )

    return output, {
        "schema_version": "1.0",
        "definition": "air-conduction threshold minus bone-conduction threshold",
        "units": "dB",
        "missing_policy": "missing_if_either_input_missing",
        "features": rows,
    }
