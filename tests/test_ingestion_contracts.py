import json
from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from fruitspoil.ingestion.contracts import (
    DataSource,
    Measurement,
    Observation,
)


def make_observation():
    return Observation(
        observation_id="OBS_001",
        source=DataSource(
            type="public_dataset",
            dataset_id="bath_banana",
        ),
        measurements={
            "temperature": Measurement(
                value=25.5,
                unit="degC",
                sensor_type="temperature",
            )
        },
    )


def test_valid_observation():
    observation = make_observation()

    assert observation.observation_id == "OBS_001"
    assert observation.measurements["temperature"].value == 25.5


def test_default_schema_version():
    observation = make_observation()

    assert observation.schema_version == "1.0"


def test_missing_observation_id_is_rejected():
    with pytest.raises(ValidationError):
        Observation(source=DataSource(type="public_dataset"))


def test_invalid_source_type_is_rejected():
    with pytest.raises(ValidationError):
        DataSource(type="unknown_source")


def test_invalid_measurement_quality_is_rejected():
    with pytest.raises(ValidationError):
        Measurement(
            value=25.5,
            unit="degC",
            sensor_type="temperature",
            quality_status="excellent",
        )


def test_unexpected_observation_field_is_rejected():
    with pytest.raises(ValidationError):
        Observation(
            observation_id="OBS_002",
            source=DataSource(type="public_dataset"),
            unexpected_field="not_allowed",
        )


def test_utc_timestamp_is_preserved():
    ts = datetime(2026, 12, 26, 12, 30, 0, tzinfo=UTC)
    observation = Observation(
        observation_id="OBS_UTC",
        timestamp=ts,
        source=DataSource(type="commercial_device"),
    )

    assert observation.timestamp == ts
    assert observation.timestamp.utcoffset() == timedelta(0)
    serialized = json.loads(observation.model_dump_json())["timestamp"]
    assert serialized == "2026-12-26T12:30:00Z"


def test_positive_offset_timestamp_is_normalized_to_utc():
    ist = timezone(timedelta(hours=5, minutes=30))
    ts = datetime(2026, 12, 26, 18, 0, 0, tzinfo=ist)
    observation = Observation(
        observation_id="OBS_POS",
        timestamp=ts,
        source=DataSource(type="commercial_device"),
    )

    assert observation.timestamp == datetime(2026, 12, 26, 12, 30, 0, tzinfo=UTC)
    assert observation.timestamp.tzinfo == UTC
    assert observation.timestamp.utcoffset() == timedelta(0)
    assert observation.timestamp.timestamp() == ts.timestamp()
    assert json.loads(observation.model_dump_json())["timestamp"] == "2026-12-26T12:30:00Z"


def test_negative_offset_timestamp_is_normalized_to_utc():
    est = timezone(timedelta(hours=-5))
    ts = datetime(2026, 12, 26, 7, 30, 0, tzinfo=est)
    observation = Observation(
        observation_id="OBS_NEG",
        timestamp=ts,
        source=DataSource(type="commercial_device"),
    )

    assert observation.timestamp == datetime(2026, 12, 26, 12, 30, 0, tzinfo=UTC)
    assert observation.timestamp.tzinfo == UTC
    assert observation.timestamp.utcoffset() == timedelta(0)
    assert observation.timestamp.timestamp() == ts.timestamp()
    assert json.loads(observation.model_dump_json())["timestamp"] == "2026-12-26T12:30:00Z"


def test_equivalent_instants_with_different_offsets_normalize_identically():
    obs_utc = Observation(
        observation_id="OBS_A",
        timestamp=datetime(2026, 12, 26, 12, 30, 0, tzinfo=UTC),
        source=DataSource(type="commercial_device"),
    )
    obs_pos = Observation(
        observation_id="OBS_B",
        timestamp="2026-12-26T18:00:00+05:30",
        source=DataSource(type="commercial_device"),
    )
    obs_neg = Observation(
        observation_id="OBS_C",
        timestamp="2026-12-26T07:30:00-05:00",
        source=DataSource(type="commercial_device"),
    )

    assert obs_utc.timestamp == obs_pos.timestamp == obs_neg.timestamp
    assert (
        json.loads(obs_utc.model_dump_json())["timestamp"]
        == json.loads(obs_pos.model_dump_json())["timestamp"]
        == json.loads(obs_neg.model_dump_json())["timestamp"]
        == "2026-12-26T12:30:00Z"
    )


def test_naive_timestamp_is_rejected():
    with pytest.raises(ValidationError, match="timezone"):
        Observation(
            observation_id="OBS_NAIVE",
            timestamp=datetime(2026, 12, 26, 12, 30, 0),
            source=DataSource(type="commercial_device"),
        )


def test_none_timestamp_is_allowed():
    observation = make_observation()

    assert observation.timestamp is None
