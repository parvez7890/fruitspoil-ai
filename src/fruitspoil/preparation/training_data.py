
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from fruitspoil.features.engineering import engineer_observations
from fruitspoil.ingestion.contracts import Observation

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data" / "processed" / "bath_banana"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "prepared" / "bath_banana"
REPORT_ROOT = PROJECT_ROOT / "reports" / "preparation"

ID_COLUMN = "Unnamed: 0"
OBSERVATION_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class FeatureManifestEntry:
    """Stable model feature definition and its source provenance."""

    name: str
    unit: str | None
    definition: str
    provenance: tuple[str, ...]
    family: str
    implementation_status: str


@dataclass(frozen=True)
class PreparedFeatureObservation:
    """Feature values and labels kept in separate fields for one observation."""

    observation_id: str
    timestamp: datetime | None
    features: dict[str, float | int | None]
    labels: dict


@dataclass(frozen=True)
class PreparedFeatureSplit:
    """One independently prepared model split."""

    name: str
    records: tuple[PreparedFeatureObservation, ...]


@dataclass(frozen=True)
class PreparedObservationFeatures:
    """Leakage-aware observation features sharing one training-derived schema."""

    manifest: tuple[FeatureManifestEntry, ...]
    splits: dict[str, PreparedFeatureSplit]
    window: timedelta
    minimum_window_observations: int


def prepare_observation_splits(
    splits: Mapping[str, Sequence[Observation]],
    *,
    window: timedelta = timedelta(hours=24),
    minimum_window_observations: int = 3,
) -> PreparedObservationFeatures:
    """Prepare train/validation/test observations with a shared feature schema.

    Each split is passed to the existing extractor independently. The training
    feature manifest defines the schema; missing evaluation values stay None,
    while evaluation-only features and observation ID overlap are rejected.
    Temporal extraction uses only records in the same split and at or before
    each observation timestamp. Labels remain outside the feature values.
    """
    if set(splits) != set(OBSERVATION_SPLITS):
        raise ValueError(
            "splits must contain exactly: " + ", ".join(OBSERVATION_SPLITS)
        )
    if any(not splits[name] for name in OBSERVATION_SPLITS):
        raise ValueError("train, validation, and test splits must be non-empty")

    seen_ids: set[str] = set()
    for split_name in OBSERVATION_SPLITS:
        ids = [observation.observation_id for observation in splits[split_name]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate observation IDs in {split_name} split")
        overlap = seen_ids.intersection(ids)
        if overlap:
            raise ValueError(
                "Observation IDs occur in multiple splits: "
                + ", ".join(sorted(overlap))
            )
        seen_ids.update(ids)

    engineered = {
        name: engineer_observations(
            list(splits[name]),
            window=window,
            minimum_window_observations=minimum_window_observations,
        )
        for name in OBSERVATION_SPLITS
    }
    training_metadata = engineered["train"].metadata
    manifest = tuple(
        FeatureManifestEntry(
            name=name,
            unit=training_metadata[name].unit,
            definition=training_metadata[name].description,
            provenance=training_metadata[name].provenance,
            family=training_metadata[name].family,
            implementation_status=training_metadata[name].status,
        )
        for name in sorted(training_metadata)
    )
    manifest_names = {entry.name for entry in manifest}

    prepared_splits: dict[str, PreparedFeatureSplit] = {}
    for split_name in OBSERVATION_SPLITS:
        extra_names = set(engineered[split_name].metadata) - manifest_names
        if extra_names:
            raise ValueError(
                f"{split_name} split contains features absent from training schema: "
                + ", ".join(sorted(extra_names))
            )
        mismatched_names = [
            name
            for name, metadata in engineered[split_name].metadata.items()
            if name in training_metadata
            and (
                metadata.unit != training_metadata[name].unit
                or metadata.family != training_metadata[name].family
                or metadata.status != training_metadata[name].status
            )
        ]
        if mismatched_names:
            raise ValueError(
                f"{split_name} split feature metadata differs from training schema: "
                + ", ".join(sorted(mismatched_names))
            )
        prepared_records = []
        for observation, extracted in zip(
            splits[split_name], engineered[split_name].records, strict=True
        ):
            prepared_records.append(
                PreparedFeatureObservation(
                    observation_id=observation.observation_id,
                    timestamp=observation.timestamp,
                    features={
                        entry.name: extracted.values.get(entry.name)
                        for entry in manifest
                    },
                    labels=dict(observation.labels),
                )
            )
        prepared_splits[split_name] = PreparedFeatureSplit(
            name=split_name,
            records=tuple(prepared_records),
        )

    return PreparedObservationFeatures(
        manifest=manifest,
        splits=prepared_splits,
        window=window,
        minimum_window_observations=minimum_window_observations,
    )


def prepare_pair(dataset_name: str, split: str) -> dict:
    dataset_dir = DATA_ROOT / dataset_name

    x_path = dataset_dir / f"{dataset_name}_x_{split}.csv"
    y_path = dataset_dir / f"{dataset_name}_y_{split}.csv"

    if not x_path.exists() or not y_path.exists():
        return {
            "dataset": dataset_name,
            "split": split,
            "status": "REVIEW",
            "reason": "Feature or label file missing",
        }
    x = pd.read_csv(x_path)
    y = pd.read_csv(y_path)

    if x.empty or y.empty:
        raise ValueError(f"{dataset_name}/{split}: Empty input file")

    if len(x) != len(y):
        raise ValueError(f"{dataset_name}/{split}: X/Y row count mismatch")

    x_ids = None
    y_ids = None

    if ID_COLUMN in x.columns and ID_COLUMN in y.columns:
        x_ids = x[ID_COLUMN]
        y_ids = y[ID_COLUMN]

        if not x_ids.equals(y_ids):
            raise ValueError(f"{dataset_name}/{split}: Observation IDs mismatch")

        if x_ids.duplicated().any():
            raise ValueError(f"{dataset_name}/{split}: Duplicate observation IDs")

        x = x.drop(columns=[ID_COLUMN])
        y = y.drop(columns=[ID_COLUMN])

    if y.shape[1] != 1:
        raise ValueError(
            f"{dataset_name}/{split}: Expected one label column, found {y.shape[1]}"
        )

    y = y.iloc[:, 0]

    if y.isna().any():
        raise ValueError(f"{dataset_name}/{split}: Missing labels")

    if not all(pd.api.types.is_numeric_dtype(x[col]) for col in x.columns):
        raise ValueError(f"{dataset_name}/{split}: Non-numeric feature columns")

    x = x.replace([np.inf, -np.inf], np.nan)

    if x.isna().any().any():
        raise ValueError(
            f"{dataset_name}/{split}: Missing or infinite feature values"
        )

    if x.shape[1] == 0:
        raise ValueError(f"{dataset_name}/{split}: No usable features")

    output_dir = OUTPUT_ROOT / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    x_output = output_dir / f"X_{split}.csv"
    y_output = output_dir / f"y_{split}.csv"

    x.to_csv(x_output, index=False)
    y.to_frame(name="label").to_csv(y_output, index=False)

    return {
        "dataset": dataset_name,
        "split": split,
        "status": "PASS",
        "observations": len(x),
        "feature_count": x.shape[1],
        "label_count": int(y.nunique()),
        "labels": sorted(y.unique().tolist()),
        "ids_verified": x_ids is not None,
        "feature_file": str(x_output.relative_to(PROJECT_ROOT)),
        "label_file": str(y_output.relative_to(PROJECT_ROOT)),
    }


def prepare_all() -> dict:
    reports = []

    for dataset_dir in sorted(DATA_ROOT.iterdir()):
        if not dataset_dir.is_dir():
            continue

        for split in ("train", "test"):
            reports.append(prepare_pair(dataset_dir.name, split))

    return {
        "project": "FruitSpoil",
        "source": "Bath Banana Sensor Dataset",
        "purpose": "Experimental ripeness classification",
        "results": reports,
        "successful_splits": sum(
            result["status"] == "PASS" for result in reports
        ),
        "total_splits": len(reports),
        "automatic_imputation": False,
        "original_train_test_splits_preserved": True,
    }


def main() -> None:
    report = prepare_all()

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_ROOT / "preparation_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("TRAINING DATA PREPARATION COMPLETED")
    print(f"Successful splits: {report['successful_splits']}")
    print(f"Total splits: {report['total_splits']}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
