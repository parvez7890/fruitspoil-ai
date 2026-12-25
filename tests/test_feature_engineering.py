from datetime import UTC, datetime, timedelta

from fruitspoil.features.engineering import engineer_observations
from fruitspoil.ingestion.contracts import DataSource, Measurement, Observation

BASE_TIME = datetime(2026, 1, 1, tzinfo=UTC)


def make_observation(
    index: int,
    *,
    timestamp: datetime | None = BASE_TIME,
    measurements: dict[str, Measurement] | None = None,
) -> Observation:
    return Observation(
        observation_id=f"OBS_{index}",
        timestamp=timestamp,
        device_id="device-1",
        sensor_id="sensor-1",
        site_id="site-1",
        batch_id="batch-1",
        source=DataSource(type="commercial_device"),
        measurements=measurements or {},
    )


def test_engineering_extracts_measurements_quality_and_provenance():
    observation = make_observation(
        1,
        measurements={
            "temperature": Measurement(
                value=20,
                unit="degC",
                sensor_type="temperature",
                quality_status="valid",
            ),
            "humidity": Measurement(
                value=60,
                unit="%RH",
                sensor_type="relative_humidity",
                quality_status="valid",
            ),
            "voc": Measurement(
                value=3,
                unit="ppm",
                sensor_type="VOC",
                quality_status="valid",
            ),
            "suspect_temperature": Measurement(
                value=100,
                unit="degC",
                sensor_type="temperature",
                quality_status="suspect",
            ),
        },
    )

    result = engineer_observations([observation])
    values = result.records[0].values

    assert values["measurement.temperature.degC.value"] == 20
    assert values["measurement.humidity.%RH.value"] == 60
    assert values["measurement.voc.ppm.value"] == 3
    assert values["measurement.suspect_temperature.degC.value"] is None
    assert values["quality.suspect_measurement_count"] == 1
    assert result.metadata["measurement.temperature.degC.value"].unit == "degC"
    assert (
        result.metadata["measurement.voc.ppm.value"].status == "experimental"
    )
    assert "temperature" in result.metadata[
        "measurement.temperature.degC.value"
    ].provenance[0]


def test_temporal_features_sort_by_timestamp_and_use_trailing_history():
    observations = [
        make_observation(
            3,
            timestamp=BASE_TIME + timedelta(hours=2),
            measurements={
                "temperature": Measurement(
                    value=24,
                    unit="degC",
                    sensor_type="temperature",
                    quality_status="valid",
                )
            },
        ),
        make_observation(
            1,
            measurements={
                "temperature": Measurement(
                    value=20,
                    unit="degC",
                    sensor_type="temperature",
                    quality_status="valid",
                )
            },
        ),
        make_observation(
            2,
            timestamp=BASE_TIME + timedelta(hours=1),
            measurements={
                "temperature": Measurement(
                    value=22,
                    unit="degC",
                    sensor_type="temperature",
                    quality_status="valid",
                )
            },
        ),
    ]

    result = engineer_observations(observations)
    by_id = {record.observation_id: record.values for record in result.records}

    assert by_id["OBS_1"]["window.temperature.degC.count"] is None
    assert by_id["OBS_2"]["window.temperature.degC.count"] is None
    assert by_id["OBS_3"]["window.temperature.degC.count"] == 3
    assert by_id["OBS_3"]["window.temperature.degC.mean"] == 22
    assert by_id["OBS_3"]["window.temperature.degC.trend_per_hour"] == 2


def test_window_features_require_valid_timestamps_and_do_not_fill_missing_values():
    missing_timestamp = make_observation(
        1,
        timestamp=None,
        measurements={
            "temperature": Measurement(
                value=20,
                unit="degC",
                sensor_type="temperature",
                quality_status="valid",
            )
        },
    )
    missing_measurement = make_observation(2)

    result = engineer_observations([missing_timestamp, missing_measurement])

    assert "window.temperature.degC.mean" in result.metadata
    assert result.records[0].values["window.temperature.degC.mean"] is None
    assert result.records[0].values["measurement.temperature.degC.value"] == 20
    assert result.records[1].values["measurement.temperature.present"] == 0
    assert result.records[1].values["measurement.temperature.degC.value"] is None
    assert missing_timestamp.measurements["temperature"].value == 20


def test_temporal_features_exclude_non_valid_quality_measurements():
    observations = [
        make_observation(
            index,
            timestamp=BASE_TIME + timedelta(hours=index),
            measurements={
                "temperature": Measurement(
                    value=index,
                    unit="degC",
                    sensor_type="temperature",
                    quality_status=("suspect" if index == 2 else "valid"),
                )
            },
        )
        for index in range(3)
    ]

    result = engineer_observations(observations)

    assert result.records[2].values["measurement.temperature.degC.value"] is None
    assert result.records[2].values["window.temperature.degC.count"] is None


def test_trend_is_not_emitted_without_distinct_timestamps():
    observations = [
        make_observation(
            index,
            measurements={
                "temperature": Measurement(
                    value=index,
                    unit="degC",
                    sensor_type="temperature",
                    quality_status="valid",
                )
            },
        )
        for index in range(3)
    ]

    result = engineer_observations(observations)

    assert result.records[0].values["window.temperature.degC.count"] == 3
    assert result.records[0].values["window.temperature.degC.trend_per_hour"] is None


def test_unverified_gas_unit_does_not_create_a_numeric_feature():
    observation = make_observation(
        1,
        measurements={
            "voc": Measurement(
                value=3,
                unit="unknown",
                sensor_type="VOC",
                quality_status="valid",
            )
        },
    )

    result = engineer_observations([observation])

    assert "measurement.voc.unknown.value" not in result.metadata
