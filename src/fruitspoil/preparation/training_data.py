from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from fruitspoil.features.engineering import engineer_observations
from fruitspoil.ingestion.contracts import Observation
from fruitspoil.preparation.bath_banana import main as main
from fruitspoil.preparation.bath_banana import prepare_all as prepare_all
from fruitspoil.preparation.bath_banana import prepare_pair as prepare_pair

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
        raise ValueError("splits must contain exactly: " + ", ".join(OBSERVATION_SPLITS))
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
                "Observation IDs occur in multiple splits: " + ", ".join(sorted(overlap))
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
                    features={entry.name: extracted.values.get(entry.name) for entry in manifest},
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


# Backward-compatible re-exports for the Bath Banana preparation helpers.
