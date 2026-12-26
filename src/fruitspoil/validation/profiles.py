"""Validation rules for FruitSpoil observation maturity levels."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

ProfileName = Literal["research", "pilot", "production"]


@dataclass(frozen=True)
class ValidationProfile:
    """Rules applied to an existing observation at a validation stage."""

    name: ProfileName
    required_fields: tuple[str, ...]
    allowed_source_types: frozenset[str]
    reject_unknown_quality: bool = False


_ALL_SOURCE_TYPES = frozenset({"public_dataset", "controlled_lab", "commercial_device"})

VALIDATION_PROFILES: Mapping[ProfileName, ValidationProfile] = MappingProxyType(
    {
        "research": ValidationProfile(
            name="research",
            required_fields=(),
            allowed_source_types=_ALL_SOURCE_TYPES,
        ),
        "pilot": ValidationProfile(
            name="pilot",
            required_fields=("timestamp", "device_id", "sensor_id", "site_id", "batch_id"),
            allowed_source_types=_ALL_SOURCE_TYPES,
        ),
        "production": ValidationProfile(
            name="production",
            required_fields=("timestamp", "device_id", "sensor_id", "site_id", "batch_id"),
            allowed_source_types=frozenset({"commercial_device"}),
            reject_unknown_quality=True,
        ),
    }
)


def get_validation_profile(profile: ProfileName | str) -> ValidationProfile:
    """Return a configured validation profile by name."""
    try:
        return VALIDATION_PROFILES[profile]  # type: ignore[index]
    except KeyError as exc:
        raise ValueError(f"Unknown validation profile: {profile}") from exc
