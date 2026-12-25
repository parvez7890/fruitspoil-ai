from datetime import UTC, datetime, timedelta

import pytest

from fruitspoil.ingestion.contracts import DataSource, Measurement, Observation
from fruitspoil.preparation.training_data import prepare_observation_splits

BASE_TIME = datetime(2026, 1, 1, tzinfo=UTC)


def make_observation(
    name: str,
    hour: int,
    measurements: dict[str, Measurement],
    *,
    labels: dict | None = None,
) -> Observation:
    return Observation(
        observation_id=name,
        timestamp=BASE_TIME + timedelta(hours=hour),
        device_id="device-1",
        sensor_id="sensor-1",
        site_id="site-1",
        batch_id="batch-1",
        source=DataSource(type="commercial_device"),
        measurements=measurements,
        labels=labels or {},
    )


def temperature(value: float) -> Measurement:
    return Measurement(
        value=value,
        unit="degC",
        sensor_type="temperature",
        quality_status="valid",
    )


def humidity(value: float) -> Measurement:
    return Measurement(
        value=value,
        unit="%RH",
        sensor_type="relative_humidity",
        quality_status="valid",
    )


def basic_splits() -> dict[str, list[Observation]]:
    return {
        "train": [
            make_observation(
                "train-1",
                0,
                {"temperature": temperature(20), "humidity": humidity(60)},
                labels={"ripeness": "green"},
            ),
            make_observation("train-2", 1, {"temperature": temperature(21)}),
        ],
        "validation": [
            make_observation("validation-1", 2, {"temperature": temperature(22)})
        ],
        "test": [make_observation("test-1", 3, {"temperature": temperature(23)})],
    }


def test_splits_share_training_schema_and_keep_missing_values_missing():
    result = prepare_observation_splits(basic_splits())
    manifest_names = {entry.name for entry in result.manifest}

    assert set(result.splits) == {"train", "validation", "test"}
    assert all(
        set(record.features) == manifest_names
        for split in result.splits.values()
        for record in split.records
    )
    assert (
        result.splits["validation"].records[0].features[
            "measurement.humidity.%RH.value"
        ]
        is None
    )
    assert result.splits["train"].records[0].labels == {"ripeness": "green"}
    assert "ripeness" not in result.splits["train"].records[0].features


def test_manifest_contains_definition_unit_provenance_family_and_status():
    result = prepare_observation_splits(basic_splits())
    entry = next(
        item
        for item in result.manifest
        if item.name == "measurement.temperature.degC.value"
    )

    assert entry.unit == "degC"
    assert "quality_status is valid" in entry.definition
    assert entry.provenance == ("Observation.measurements['temperature'].value",)
    assert entry.family == "temperature"
    assert entry.implementation_status == "implemented"


def test_splits_are_reproducible_for_identical_inputs_and_configuration():
    splits = basic_splits()
    first = prepare_observation_splits(splits, window=timedelta(hours=6))
    second = prepare_observation_splits(splits, window=timedelta(hours=6))

    assert first == second
    assert first.window == timedelta(hours=6)


def test_temporal_windows_are_isolated_between_splits():
    splits = {
        "train": [
            make_observation("train-1", 0, {"temperature": temperature(20)}),
            make_observation("train-2", 1, {"temperature": temperature(21)}),
        ],
        "validation": [
            make_observation("validation-1", 2, {"temperature": temperature(22)})
        ],
        "test": [make_observation("test-1", 3, {"temperature": temperature(23)})],
    }

    result = prepare_observation_splits(splits)

    assert (
        result.splits["test"].records[0].features["window.temperature.degC.count"]
        is None
    )


def test_future_observations_do_not_enter_historical_windows():
    splits = basic_splits()
    splits["train"] = [
        make_observation("train-0", 0, {"temperature": temperature(1)}),
        make_observation("train-1", 1, {"temperature": temperature(2)}),
        make_observation("train-2", 2, {"temperature": temperature(3)}),
        make_observation("train-future", 10, {"temperature": temperature(100)}),
    ]

    result = prepare_observation_splits(splits)
    historical = next(
        record
        for record in result.splits["train"].records
        if record.observation_id == "train-2"
    )

    assert historical.features["window.temperature.degC.count"] == 3
    assert historical.features["window.temperature.degC.mean"] == 2


def test_cross_split_observation_id_overlap_is_rejected():
    splits = basic_splits()
    splits["test"] = [make_observation("train-1", 3, {"temperature": temperature(23)})]

    with pytest.raises(ValueError, match="occur in multiple splits"):
        prepare_observation_splits(splits)


def test_evaluation_only_features_are_rejected_instead_of_dropped():
    splits = basic_splits()
    splits["test"] = [
        make_observation(
            "test-1",
            3,
            {
                "temperature": temperature(23),
                "pressure": Measurement(
                    value=100,
                    unit="kPa",
                    sensor_type="pressure",
                    quality_status="valid",
                ),
            },
        )
    ]

    with pytest.raises(ValueError, match="absent from training schema"):
        prepare_observation_splits(splits)


def test_evaluation_feature_family_must_match_training_manifest():
    splits = basic_splits()
    splits["train"] = [
        make_observation(
            "train-1",
            0,
            {
                "environment": Measurement(
                    value=20,
                    unit="degC",
                    sensor_type="temperature",
                    quality_status="valid",
                )
            },
        )
    ]
    splits["validation"] = [
        make_observation(
            "validation-1",
            1,
            {
                "environment": Measurement(
                    value=20,
                    unit="degC",
                    sensor_type="pressure",
                    quality_status="valid",
                )
            },
        )
    ]

    with pytest.raises(ValueError, match="metadata differs from training schema"):
        prepare_observation_splits(splits)
