from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .features import derive_air_bone_gap_features
from .labels import (
    ASHA_DEGREE_CONTRACT,
    HEARING_TYPE_CONTRACT,
    TYMPANOGRAM_CONTRACT,
    WHO_DEGREE_CONTRACT,
    LabelProvenance,
)
from .provenance import file_sha256

EARS = ("right", "left")
FREQUENCIES = (500, 1000, 2000, 4000)
AC = tuple(f"{ear}_{hz}Hz" for ear in EARS for hz in FREQUENCIES)
BC = tuple(f"bc_{column}" for column in AC)
ABG = tuple(f"{ear}_ABG_{hz}Hz" for ear in EARS for hz in FREQUENCIES)
PTA = tuple(f"{ear}_PTA" for ear in EARS)
TYMP_FIELDS = ("Vea", "peak_daPa", "peak_mmho", "Width_daPa")
TYMP = tuple(f"tymp_{ear}_{field}" for ear in EARS for field in TYMP_FIELDS)
FEATURE_GROUPS = {"ac": AC, "bc": BC, "abg": ABG, "pta": PTA, "tympanometry": TYMP}
FEATURE_COLUMNS = tuple(column for columns in FEATURE_GROUPS.values() for column in columns)

DEGREE_CONTRACTS = {
    "WHO": (WHO_DEGREE_CONTRACT, (20, 35, 50, 65, 80, 95)),
    "ASHA": (ASHA_DEGREE_CONTRACT, (15, 25, 40, 55, 70, 90)),
}
DEGREE_BY_HEAD = {
    f"hearing_degree_{scale}_PTAbased_{ear}": contract.classes
    for scale, (contract, _) in DEGREE_CONTRACTS.items()
    for ear in EARS
}
TYPE_BY_HEAD = {f"hearing_type_{ear}": HEARING_TYPE_CONTRACT.classes for ear in EARS}
TYMP_BY_HEAD = {f"tymp_{ear}_type": TYMPANOGRAM_CONTRACT.classes for ear in EARS}
CLASSES_BY_HEAD = {**DEGREE_BY_HEAD, **TYPE_BY_HEAD, **TYMP_BY_HEAD}

PROVENANCE_BY_HEAD = {
    **dict.fromkeys(DEGREE_BY_HEAD, LabelProvenance(
        "Ear-specific four-frequency air-conduction PTA bins",
        "Study rule implementation", "WHO and ASHA/Clark hearing-level bins",
        "Closed grade set and audited cutpoints", "public-v1",
    )),
    **dict.fromkeys(TYPE_BY_HEAD, LabelProvenance(
        "Ordered bilateral AC/BC/ABG rules applied per ear to OHHR",
        "Study rule implementation", "AC/BC <=20 dB HL; any ABG >=15 dB",
        "Rule-derived audiogram classification", "public-v1",
    )),
    **dict.fromkeys(TYMP_BY_HEAD, LabelProvenance(
        "CDC source tympanogram codes mapped to A/B/C",
        "NHANES source codebook and study mapping",
        "CDC P_AUX 2017–March 2020",
        "Closed category and missing-code mapping", "public-v1",
    )),
}

SOURCE_SHA256 = {
    "nhanes": "0b7263c229d558e651de2a22207634266b8abf6e97827ba21c4568a0e1f6c4ea",
    "ohhr": "381fa4bcad51541403313ece33cba3480a8859aee88013ba83df0ad107452323",
}
NHANES_AC_FIELDS = ("AUXU500", "AUXU1K1", "AUXU2K", "AUXU4K")
NHANES_TYMP_FIELDS = ("AUXTPV", "AUXTMEP", "AUXTCOM", "AUXTWID")


def _degree_labels(frame: pd.DataFrame) -> None:
    for ear in EARS:
        frequencies = [f"{ear}_{hz}Hz" for hz in FREQUENCIES]
        pta = frame[frequencies].mean(axis=1, skipna=False)
        frame[f"{ear}_PTA"] = pta.round(1)
        for scale, (contract, bounds) in DEGREE_CONTRACTS.items():
            frame[f"hearing_degree_{scale}_PTAbased_{ear}"] = pd.cut(
                pta, [-np.inf, *bounds, np.inf], right=(scale == "ASHA"), labels=contract.classes
            ).astype("string")


def _attach_keys(frame: pd.DataFrame, source: str, patient_ids: pd.Series, exam_ids: pd.Series) -> pd.DataFrame:
    if patient_ids.isna().any() or exam_ids.isna().any() or exam_ids.duplicated().any():
        raise ValueError(f"{source}: invalid public participant or examination identifiers")

    def digest(kind: str, value: object) -> str:
        return sha256(f"public-v1:{source}:{kind}:{value}".encode("utf-8")).hexdigest()

    frame["patient_key"] = [digest("p", int(value)) for value in patient_ids]
    frame["examination_key"] = [digest("e", int(value)) for value in exam_ids]
    frame["source_dataset"] = source
    return frame


def _nhanes(path: Path) -> pd.DataFrame:
    raw = pd.read_sas(path, format="xport")
    columns = {
        f"{source}{ear[0].upper()}": f"{ear}_{hz}Hz"
        for ear in EARS for source, hz in zip(NHANES_AC_FIELDS, FREQUENCIES, strict=True)
    }
    columns.update({
        f"{source}{ear[0].upper()}": f"tymp_{ear}_{field}"
        for ear in EARS for source, field in zip(NHANES_TYMP_FIELDS, TYMP_FIELDS, strict=True)
    })
    frame = raw[list(columns)].rename(columns=columns).copy()
    core = frame[list(AC)]
    valid = core.notna().all(axis=1) & ~core.eq(888).any(axis=1)
    frame = frame.loc[valid].copy()
    frame.loc[:, list(AC)] = frame[list(AC)].replace(666, 120)
    for ear in EARS:
        head = f"tymp_{ear}_type"
        codes = raw.loc[valid, f"AUATYMT{ear[0].upper()}"].str.decode("ascii").replace(
            {"88888": pd.NA, "99999": pd.NA}
        )
        canonical, _, _ = TYMPANOGRAM_CONTRACT.normalize_series(codes, provenance=PROVENANCE_BY_HEAD[head])
        frame[head] = canonical.set_axis(frame.index)
    _degree_labels(frame)
    ids = raw.loc[valid, "SEQN"]
    return _attach_keys(frame, "nhanes", ids, ids)


def _ohhr(path: Path) -> pd.DataFrame:
    with ZipFile(path) as archive:
        audiograms, lines, points = (
            pd.DataFrame(json.loads(archive.read(f"data/{name}.json")))
            for name in ("audiogram", "audiogram_line", "audiogram_point")
        )
    lines = lines.loc[lines["type"].eq("htl") & lines["transducertype"].isin(("ac", "bc"))]
    points = points.loc[points["frequency"].isin(FREQUENCIES)].merge(
        lines[["audiogramlineid", "audiogramid", "side", "transducertype"]],
        on="audiogramlineid", validate="many_to_one",
    )
    points["feature"] = (
        points["transducertype"].map({"ac": "", "bc": "bc_"})
        + points["side"] + "_" + points["frequency"].astype(str) + "Hz"
    )
    frame = points.pivot(index="audiogramid", columns="feature", values="level").reindex(columns=[*AC, *BC])
    frame.columns.name = None
    frame = frame.dropna(subset=list(AC)).copy()
    _degree_labels(frame)
    eligible_bc = frame["bc_right_500Hz"].notna()
    frame.loc[~eligible_bc, list(BC)] = np.nan
    for ear in EARS:
        ac = frame[[f"{ear}_{hz}Hz" for hz in FREQUENCIES]]
        bc = frame[[f"bc_{ear}_{hz}Hz" for hz in FREQUENCIES]]
        ac_good = ac.le(20).all(axis=1)
        bc_good = bc.le(20).all(axis=1)
        has_gap = ((ac.to_numpy() - bc.to_numpy()) >= 15).any(axis=1)
        labels = np.select(
            [ac_good & bc_good, has_gap & bc_good, has_gap & ~bc_good, ~has_gap & ~ac_good],
            ["WNL", "CHL", "MHL", "SNHL"], default="Unclassified",
        )
        frame[f"hearing_type_{ear}"] = pd.Series(labels, index=frame.index, dtype="string").where(
            eligible_bc & (labels != "Unclassified")
        )
    ids = audiograms.set_index("audiogramid", verify_integrity=True).loc[frame.index, "clientid"]
    return _attach_keys(frame, "ohhr", ids, ids.index.to_series())


def load_public_study(nhanes: Path, ohhr: Path) -> pd.DataFrame:
    for source, path in {"nhanes": nhanes, "ohhr": ohhr}.items():
        if file_sha256(path) != SOURCE_SHA256[source]:
            raise ValueError(f"{source}: input does not match the documented official data version")
    columns = ["patient_key", "examination_key", "source_dataset", *FEATURE_COLUMNS, *CLASSES_BY_HEAD]
    frame = pd.concat([_nhanes(nhanes), _ohhr(ohhr)], ignore_index=True)
    frame, _ = derive_air_bone_gap_features(frame)
    return frame.loc[:, columns]
