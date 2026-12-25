"""Reusable, descriptive feature extraction from validated observations.

This module computes sensor summaries only. It does not infer spoilage or fit
data-dependent transforms. Callers should pass one already defined data split
at a time so temporal windows cannot cross split boundaries.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from fruitspoil.ingestion.contracts import Observation

FeatureStatus = Literal["implemented", "experimental"]
QUALITY_STATUSES = ("valid", "suspect", "invalid", "unknown")
UNVERIFIED_UNITS = {
    "",
    "na",
    "n/a",
    "none",
    "null",
    "unknown",
    "unverified",
    "not documented",
}


@dataclass(frozen=True)
class FeatureMetadata:
    """Description and raw measurement provenance for an engineered feature."""

    unit: str | None
    provenance: tuple[str, ...]
    family: str
    status: FeatureStatus
    description: str


@dataclass(frozen=True)
class EngineeredObservation:
    """Features for one source observation, keyed by its original identifier."""

    observation_id: str
    timestamp: datetime | None
    values: dict[str, float | int | None]


@dataclass(frozen=True)
class FeatureEngineeringResult:
    """Feature rows and their shared feature manifest."""

    records: tuple[EngineeredObservation, ...]
    metadata: dict[str, FeatureMetadata]


def _feature_family(name: str, sensor_type: str) -> tuple[str, FeatureStatus]:
    text = f"{name} {sensor_type}".lower().replace("_", " ").replace("-", " ")
    if re.search(r"\b(temp|temperature)\b", text):
        return "temperature", "implemented"
    if re.search(r"\b(relative humidity|humidity|rh)\b", text):
        return "relative_humidity", "implemented"
    if re.search(r"\b(voc|gas|tgs\w*|sgp\w*)\b", text):
        return "gas_voc", "experimental"
    return "measurement", "implemented"


def _measurement_stem(name: str, unit: str) -> str:
    return f"measurement.{name}.{unit}"


def _has_usable_unit(unit: str) -> bool:
    normalized = unit.strip().lower().replace("_", " ").replace("-", " ")
    return normalized not in UNVERIFIED_UNITS


def _series_identity(
    observation: Observation,
    measurement_name: str,
    unit: str,
    sensor_type: str,
) -> tuple[str | None, ...]:
    return (
        observation.device_id,
        observation.sensor_id,
        observation.site_id,
        observation.batch_id,
        observation.source.type,
        observation.source.dataset_id,
        observation.source.source_reference,
        measurement_name,
        unit,
        sensor_type,
    )


def engineer_observations(
    observations: list[Observation] | tuple[Observation, ...],
    *,
    window: timedelta = timedelta(hours=24),
    minimum_window_observations: int = 3,
) -> FeatureEngineeringResult:
    """Extract direct, quality-aware and trailing time-window features.

    Temporal features use valid readings from the same identified device and
    sensor, in timestamp order, within the inclusive trailing window ending at
    each observation's timestamp. No temporal features are emitted when that
    identity or an aware timestamp is unavailable. Returned rows retain input
    order, but calculations never depend on it.
    """
    if window <= timedelta(0):
        raise ValueError("window must be positive")
    if minimum_window_observations < 2:
        raise ValueError("minimum_window_observations must be at least 2")

    records = tuple(observations)
    measurement_units: dict[str, set[str]] = defaultdict(set)
    measurement_provenance: dict[tuple[str, str], set[str]] = defaultdict(set)
    series: dict[
        tuple[str | None, ...], list[tuple[datetime, int, float]]
    ] = defaultdict(list)

    for index, observation in enumerate(records):
        for name, measurement in observation.measurements.items():
            measurement_units[name].add(measurement.unit)
            measurement_provenance[(name, measurement.unit)].add(
                f"Observation.measurements[{name!r}].value"
            )
            if (
                measurement.quality_status == "valid"
                and _has_usable_unit(measurement.unit)
                and observation.timestamp is not None
                and observation.device_id is not None
                and observation.sensor_id is not None
            ):
                identity = _series_identity(
                    observation, name, measurement.unit, measurement.sensor_type
                )
                series[identity].append(
                    (observation.timestamp, index, measurement.value)
                )

    feature_metadata: dict[str, FeatureMetadata] = {}
    feature_names: set[str] = set()
    for name, units in measurement_units.items():
        feature_names.add(f"measurement.{name}.present")
        feature_metadata[f"measurement.{name}.present"] = FeatureMetadata(
            unit="boolean",
            provenance=(f"Observation.measurements[{name!r}]",),
            family="measurement_quality",
            status="implemented",
            description="Whether this measurement is present in the observation.",
        )
        for quality in QUALITY_STATUSES:
            key = f"measurement.{name}.quality.{quality}"
            feature_names.add(key)
            feature_metadata[key] = FeatureMetadata(
                unit="boolean",
                provenance=(f"Observation.measurements[{name!r}].quality_status",),
                family="measurement_quality",
                status="implemented",
                description=f"Whether the measurement quality status is {quality}.",
            )
        for unit in units:
            if not _has_usable_unit(unit):
                continue
            key = f"{_measurement_stem(name, unit)}.value"
            feature_names.add(key)
            example = next(
                measurement
                for observation in records
                for measurement_name, measurement in observation.measurements.items()
                if measurement_name == name and measurement.unit == unit
            )
            family, status = _feature_family(name, example.sensor_type)
            feature_metadata[key] = FeatureMetadata(
                unit=unit,
                provenance=tuple(sorted(measurement_provenance[(name, unit)])),
                family=family,
                status=status,
                description=(
                    "Observed sensor value; populated only when quality_status is valid."
                ),
            )
            for suffix, unit_name, description in (
                ("count", "count", "Valid readings in the trailing time window."),
                ("mean", unit, "Mean valid reading in the trailing time window."),
                ("std", unit, "Population standard deviation in the trailing time window."),
                ("min", unit, "Minimum valid reading in the trailing time window."),
                ("max", unit, "Maximum valid reading in the trailing time window."),
                (
                    "trend_per_hour",
                    f"{unit}/hour",
                    "Least-squares trend over the trailing time window.",
                ),
            ):
                temporal_key = f"window.{name}.{unit}.{suffix}"
                feature_names.add(temporal_key)
                feature_metadata[temporal_key] = FeatureMetadata(
                    unit=unit_name,
                    provenance=(f"Observation.measurements[{name!r}].value",),
                    family=family,
                    status=status,
                    description=description,
                )

    quality_names = {
        f"quality.{quality}_measurement_count" for quality in QUALITY_STATUSES
    }
    feature_names.update(quality_names)
    for quality in QUALITY_STATUSES:
        feature_metadata[f"quality.{quality}_measurement_count"] = FeatureMetadata(
            unit="count",
            provenance=("Observation.measurements[*].quality_status",),
            family="measurement_quality",
            status="implemented",
            description=f"Count of measurements marked {quality}.",
        )

    row_values: list[dict[str, float | int | None]] = []
    for observation in records:
        values: dict[str, float | int | None] = {
            key: 0 for key in feature_names if key.endswith("_count")
        }
        for name, units in measurement_units.items():
            measurement = observation.measurements.get(name)
            values[f"measurement.{name}.present"] = int(measurement is not None)
            for quality in QUALITY_STATUSES:
                values[f"measurement.{name}.quality.{quality}"] = int(
                    measurement is not None and measurement.quality_status == quality
                )
            for unit in units:
                if _has_usable_unit(unit):
                    values[f"{_measurement_stem(name, unit)}.value"] = None

        for name, measurement in observation.measurements.items():
            values[f"quality.{measurement.quality_status}_measurement_count"] += 1
            if measurement.quality_status == "valid" and _has_usable_unit(
                measurement.unit
            ):
                values[f"{_measurement_stem(name, measurement.unit)}.value"] = (
                    measurement.value
                )
        row_values.append(values)

    temporal_values: dict[int, dict[str, float | int]] = defaultdict(dict)
    for identity, points in series.items():
        points.sort(key=lambda point: (point[0], point[1]))
        name = str(identity[7])
        unit = str(identity[8])
        stem = f"window.{name}.{unit}"

        for timestamp, index, _ in points:
            lower_bound = timestamp - window
            selected = [
                (point_time, value)
                for point_time, _, value in points
                if lower_bound <= point_time <= timestamp
            ]
            if len(selected) < minimum_window_observations:
                continue
            values = [value for _, value in selected]
            elapsed_hours = [
                (point_time - lower_bound).total_seconds() / 3600
                for point_time, _ in selected
            ]
            mean_time = sum(elapsed_hours) / len(elapsed_hours)
            mean_value = sum(values) / len(values)
            denominator = sum((value - mean_time) ** 2 for value in elapsed_hours)
            trend = (
                sum(
                    (time_value - mean_time) * (reading - mean_value)
                    for time_value, reading in zip(elapsed_hours, values, strict=True)
                )
                / denominator
                if denominator > 0 else None
            )
            computed = {
                f"{stem}.count": len(values),
                f"{stem}.mean": mean_value,
                f"{stem}.std": math.sqrt(
                    sum((value - mean_value) ** 2 for value in values) / len(values)
                ),
                f"{stem}.min": min(values),
                f"{stem}.max": max(values),
            }
            if trend is not None:
                computed[f"{stem}.trend_per_hour"] = trend
            temporal_values[index].update(computed)

    output_records = []
    for index, observation in enumerate(records):
        values = {key: row_values[index].get(key) for key in feature_names}
        values.update(temporal_values.get(index, {}))
        output_records.append(
            EngineeredObservation(
                observation_id=observation.observation_id,
                timestamp=observation.timestamp,
                values=values,
            )
        )

    return FeatureEngineeringResult(
        records=tuple(output_records),
        metadata=feature_metadata,
    )
