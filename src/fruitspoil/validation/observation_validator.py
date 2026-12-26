"""Profile-based validation for ingestion observations."""

from dataclasses import dataclass

from fruitspoil.ingestion.contracts import Observation
from fruitspoil.validation.profiles import (
    ProfileName,
    ValidationProfile,
    get_validation_profile,
)


@dataclass(frozen=True)
class ObservationValidationResult:
    """Validation outcome that leaves the input observation untouched."""

    profile: str
    valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def validate_observation(
    observation: Observation,
    profile: ProfileName | str,
) -> ObservationValidationResult:
    """Check an observation against a named profile without changing it."""
    selected: ValidationProfile = get_validation_profile(profile)
    errors: list[str] = []
    warnings: list[str] = []

    for field in selected.required_fields:
        if getattr(observation, field) is None:
            errors.append(f"{field} is required for the {selected.name} profile")

    if observation.source.type not in selected.allowed_source_types:
        errors.append(
            f"source type '{observation.source.type}' is not allowed for the "
            f"{selected.name} profile"
        )

    for name, measurement in observation.measurements.items():
        if selected.reject_unknown_quality and measurement.quality_status == "unknown":
            errors.append(
                f"measurement '{name}' has unknown quality status in the {selected.name} profile"
            )
        elif measurement.quality_status in {"suspect", "invalid"}:
            warnings.append(
                f"measurement '{name}' retains quality status '{measurement.quality_status}'"
            )

    return ObservationValidationResult(
        profile=selected.name,
        valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )
