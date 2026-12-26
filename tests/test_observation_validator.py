from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from fruitspoil.ingestion.contracts import DataSource, Measurement, Observation
from fruitspoil.validation.observation_validator import validate_observation
from fruitspoil.validation.profiles import VALIDATION_PROFILES


def make_observation(**overrides) -> Observation:
    fields = {
        "observation_id": "OBS_001",
        "timestamp": datetime(2026, 12, 26, tzinfo=UTC),
        "device_id": "device-1",
        "sensor_id": "sensor-1",
        "site_id": "site-1",
        "batch_id": "batch-1",
        "source": DataSource(type="commercial_device"),
        "measurements": {
            "temperature": Measurement(
                value=25.5,
                unit="degC",
                sensor_type="temperature",
                quality_status="valid",
            )
        },
    }
    fields.update(overrides)
    return Observation(**fields)


def test_exactly_three_validation_profiles_are_defined():
    assert set(VALIDATION_PROFILES) == {"research", "pilot", "production"}


def test_registered_profiles_are_immutable():
    with pytest.raises(TypeError):
        VALIDATION_PROFILES["research"] = VALIDATION_PROFILES["pilot"]


def test_valid_research_observation():
    observation = make_observation(
        timestamp=None,
        device_id=None,
        sensor_id=None,
        site_id=None,
        batch_id=None,
        source=DataSource(type="public_dataset", dataset_id="dataset-1"),
    )

    result = validate_observation(observation, "research")

    assert result.valid
    assert not result.errors


def test_pilot_rejects_missing_required_metadata():
    observation = make_observation(site_id=None)

    result = validate_observation(observation, "pilot")

    assert not result.valid
    assert any("site_id is required" in error for error in result.errors)


@pytest.mark.parametrize("profile", ["pilot", "production"])
def test_profile_rejects_missing_timestamp(profile):
    observation = make_observation(timestamp=None)

    result = validate_observation(observation, profile)

    assert not result.valid
    assert any("timestamp is required" in error for error in result.errors)


@pytest.mark.parametrize("profile", ["pilot", "production"])
@pytest.mark.parametrize("field", ["device_id", "sensor_id", "site_id", "batch_id"])
def test_profile_rejects_missing_required_identifier(profile, field):
    observation = make_observation(**{field: None})

    result = validate_observation(observation, profile)

    assert not result.valid
    assert any(f"{field} is required" in error for error in result.errors)


@pytest.mark.parametrize(
    "timestamp",
    ["not-a-timestamp", datetime(2026, 12, 26)],
    ids=["malformed", "timezone-naive"],
)
def test_observation_contract_rejects_invalid_timestamps(timestamp):
    with pytest.raises(ValidationError):
        make_observation(timestamp=timestamp)


def test_valid_pilot_observation():
    result = validate_observation(make_observation(), "pilot")

    assert result.valid
    assert not result.errors


def test_production_rejects_unknown_measurement_quality():
    observation = make_observation(
        measurements={
            "temperature": Measurement(
                value=25.5,
                unit="degC",
                sensor_type="temperature",
                quality_status="unknown",
            )
        }
    )

    result = validate_observation(observation, "production")

    assert not result.valid
    assert any("unknown quality status" in error for error in result.errors)


def test_production_rejects_non_commercial_sources():
    observation = make_observation(source=DataSource(type="controlled_lab"))

    result = validate_observation(observation, "production")

    assert not result.valid
    assert any("not allowed" in error for error in result.errors)


def test_suspect_and_invalid_measurements_are_preserved():
    observation = make_observation(
        measurements={
            "suspect_reading": Measurement(
                value=26,
                unit="degC",
                sensor_type="temperature",
                quality_status="suspect",
            ),
            "invalid_reading": Measurement(
                value=27,
                unit="degC",
                sensor_type="temperature",
                quality_status="invalid",
            ),
        }
    )

    result = validate_observation(observation, "production")

    assert result.valid
    assert observation.measurements["suspect_reading"].quality_status == "suspect"
    assert observation.measurements["invalid_reading"].quality_status == "invalid"
    assert len(result.warnings) == 2


def test_unknown_validation_profile_is_rejected():
    with pytest.raises(ValueError, match="Unknown validation profile: staging"):
        validate_observation(make_observation(), "staging")
