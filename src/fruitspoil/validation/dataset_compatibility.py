import json
from itertools import combinations
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
REGISTRY_PATH = PROJECT_ROOT / "configs" / "dataset_registry.json"
REPORT_PATH = PROJECT_ROOT / "reports" / "compatibility" / "compatibility_report.json"

UNKNOWN_VALUES = {
    None,
    "",
    "unknown",
    "unverified",
    "partially_documented",
    "not_documented",
    "null",
}


def is_verified(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in UNKNOWN_VALUES
    return value is not None


def flatten_dataset_groups(registry: dict) -> list[dict]:
    """Create comparison units from top-level datasets and nested groups."""
    units = []

    for dataset_id, dataset in registry.get("datasets", {}).items():
        groups = dataset.get("dataset_groups")

        if not groups:
            units.append(
                {
                    "unit_id": dataset_id,
                    "parent_dataset": dataset_id,
                    **dataset,
                }
            )
            continue

        for group_id, group in groups.items():
            units.append(
                {
                    **dataset,
                    **group,
                    "unit_id": f"{dataset_id}/{group_id}",
                    "parent_dataset": dataset_id,
                    "group_id": group_id,
                }
            )

    return units


def assess_unit(unit: dict) -> dict:
    required_fields = [
        "commodity",
        "application",
        "cultivar",
        "labels",
        "measurement_metadata",
        "identifiers",
    ]

    missing = [field for field in required_fields if field not in unit or unit[field] is None]

    measurement = unit.get("measurement_metadata", {})
    labels = unit.get("labels", {})

    uncertain = []

    for field in ("feature_units", "sensor_models", "sampling_frequency"):
        if not is_verified(measurement.get(field)):
            uncertain.append(f"measurement_metadata.{field}")

    if not is_verified(labels.get("meaning")):
        uncertain.append("labels.meaning")

    if not is_verified(unit.get("cultivar")):
        uncertain.append("cultivar")

    if missing:
        status = "FAIL"
    elif uncertain:
        status = "REVIEW"
    else:
        status = "PASS"

    return {
        "unit_id": unit["unit_id"],
        "parent_dataset": unit["parent_dataset"],
        "group_id": unit.get("group_id"),
        "feature_count": unit.get("feature_count"),
        "feature_types": unit.get("feature_types", []),
        "metadata_status": status,
        "missing_fields": missing,
        "uncertain_fields": uncertain,
    }


def compare_units(a: dict, b: dict) -> dict:
    reasons = []

    if a.get("commodity") != b.get("commodity"):
        return {
            "comparison": f"{a['unit_id']} vs {b['unit_id']}",
            "status": "INCOMPATIBLE",
            "reasons": ["Different commodities"],
            "automatic_merging_allowed": False,
        }

    if a.get("application") != b.get("application"):
        return {
            "comparison": f"{a['unit_id']} vs {b['unit_id']}",
            "status": "INCOMPATIBLE",
            "reasons": ["Different prediction applications"],
            "automatic_merging_allowed": False,
        }

    for unit in (a, b):
        metadata = unit.get("measurement_metadata", {})
        labels = unit.get("labels", {})

        if not is_verified(metadata.get("feature_units")):
            reasons.append(f"{unit['unit_id']}: feature units unverified")

        if not is_verified(metadata.get("sensor_models")):
            reasons.append(f"{unit['unit_id']}: sensor models unverified")

        if not is_verified(labels.get("meaning")):
            reasons.append(f"{unit['unit_id']}: label meaning unverified")

    types_a = set(a.get("feature_types", []))
    types_b = set(b.get("feature_types", []))

    if types_a != types_b:
        reasons.append("Different feature modalities; feature mapping required")

    if a.get("parent_dataset") == b.get("parent_dataset"):
        reasons.append(
            "Groups share one source dataset; cross-group observation alignment "
            "has not been established"
        )

    status = "REVIEW" if reasons else "CONDITIONALLY_COMPATIBLE"

    return {
        "comparison": f"{a['unit_id']} vs {b['unit_id']}",
        "status": status,
        "reasons": reasons,
        "automatic_merging_allowed": False,
    }


def run_assessment() -> dict:
    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        registry = json.load(file)

    units = flatten_dataset_groups(registry)
    unit_reports = [assess_unit(unit) for unit in units]

    comparisons = [compare_units(a, b) for a, b in combinations(units, 2)]

    return {
        "project": registry.get("project", "FruitSpoil"),
        "comparison_unit_count": len(units),
        "source_dataset_count": len(registry.get("datasets", {})),
        "unit_assessments": unit_reports,
        "pairwise_comparison_count": len(comparisons),
        "pairwise_comparisons": comparisons,
        "automatic_merging_allowed": False,
        "interpretation": (
            "Compatibility is a metadata and feature-schema assessment only. "
            "It does not establish predictive validity or independent "
            "generalization. Groups must not be merged without verified "
            "observation alignment and compatible measurement definitions."
        ),
    }


def main() -> None:
    report = run_assessment()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("COMPATIBILITY ASSESSMENT COMPLETED")
    print(f"Source datasets: {report['source_dataset_count']}")
    print(f"Comparison units: {report['comparison_unit_count']}")
    print(f"Pairwise comparisons: {report['pairwise_comparison_count']}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
