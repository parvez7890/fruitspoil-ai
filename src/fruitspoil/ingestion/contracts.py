import math
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class DataSource(BaseModel):
    """Identifies where an observation originated."""

    model_config = ConfigDict(extra="forbid")

    type: Literal[
        "public_dataset",
        "controlled_lab",
        "commercial_device",
    ]

    dataset_id: str | None = None
    source_reference: str | None = None

    @field_validator("dataset_id", "source_reference")
    @classmethod
    def validate_optional_identifiers(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Identifier cannot be blank")
        return value


class Measurement(BaseModel):
    """Represents one measured value and its metadata."""

    model_config = ConfigDict(extra="forbid")

    value: float
    unit: str
    sensor_type: str

    quality_status: Literal[
        "valid",
        "suspect",
        "invalid",
        "unknown",
    ] = "unknown"

    @field_validator("value")
    @classmethod
    def validate_finite_value(cls, value):
        if not math.isfinite(value):
            raise ValueError("Measurement must be finite")
        return value

    @field_validator("unit", "sensor_type")
    @classmethod
    def validate_measurement_metadata(cls, value):
        if not value.strip():
            raise ValueError("Measurement metadata cannot be blank")
        return value


class Observation(BaseModel):
    """Standardised FruitSpoil observation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"

    observation_id: str
    timestamp: datetime | None = None

    device_id: str | None = None
    sensor_id: str | None = None

    site_id: str | None = None
    batch_id: str | None = None

    commodity: str = "banana"

    source: DataSource

    measurements: dict[str, Measurement] = Field(default_factory=dict)

    labels: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "observation_id",
        "device_id",
        "sensor_id",
        "site_id",
        "batch_id",
        "commodity",
    )
    @classmethod
    def validate_identifiers(cls, value):
        if value is not None and not value.strip():
            raise ValueError("Field cannot be blank")
        return value

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp_timezone(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.utcoffset() is None:
            raise ValueError("Timestamp must include timezone information")
        return value.astimezone(UTC)
