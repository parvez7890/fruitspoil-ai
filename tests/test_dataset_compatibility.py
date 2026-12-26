import hashlib
import json

import pytest

from fruitspoil.validation import dataset_compatibility as compat


def _verified_unit(unit_id: str, **overrides) -> dict:
    unit = {
        "unit_id": unit_id,
        "parent_dataset": unit_id.split("/")[0],
        "commodity": "banana",
        "application": "ripeness_stage_classification",
        "cultivar": "Cavendish",
        "feature_count": 4,
        "feature_types": ["environmental"],
        "labels": {"meaning": "verified_stage_1_to_5"},
        "measurement_metadata": {
            "feature_units": "degC",
            "sensor_models": "SHT31",
            "sampling_frequency": "1Hz",
        },
        "identifiers": {"observation_ids_available": True},
    }
    unit.update(overrides)
    return unit


def test_is_verified_rejects_unknown_sentinels_and_accepts_concrete_values():
    for sentinel in (None, "", "  ", "unknown", "unverified", "partially_documented", "null"):
        assert compat.is_verified(sentinel) is False
    assert compat.is_verified("degC") is True
    assert compat.is_verified(True) is True


def test_flatten_dataset_groups_handles_nested_and_flat_datasets():
    registry = {
        "datasets": {
            "flat": {"commodity": "banana"},
            "grouped": {
                "commodity": "banana",
                "dataset_groups": {
                    "g1": {"feature_count": 3},
                    "g2": {"feature_count": 5},
                },
            },
        }
    }

    units = compat.flatten_dataset_groups(registry)

    assert [u["unit_id"] for u in units] == ["flat", "grouped/g1", "grouped/g2"]
    assert units[1]["parent_dataset"] == "grouped"
    assert units[1]["group_id"] == "g1"


def test_assess_unit_statuses_pass_review_and_fail():
    assert compat.assess_unit(_verified_unit("ds_a"))["metadata_status"] == "PASS"

    review = compat.assess_unit(_verified_unit("ds_b", cultivar="unknown"))
    assert review["metadata_status"] == "REVIEW"
    assert "cultivar" in review["uncertain_fields"]

    failed = compat.assess_unit({"unit_id": "ds_c", "parent_dataset": "ds_c"})
    assert failed["metadata_status"] == "FAIL"
    assert "commodity" in failed["missing_fields"]


def test_compare_units_marks_incompatible_commodity_and_application():
    a = _verified_unit("ds_a")
    diff_commodity = _verified_unit("ds_b", commodity="mango")
    diff_app = _verified_unit("ds_c", application="spoilage_onset")

    res_comm = compat.compare_units(a, diff_commodity)
    res_app = compat.compare_units(a, diff_app)

    assert res_comm["status"] == "INCOMPATIBLE"
    assert res_comm["automatic_merging_allowed"] is False
    assert res_app["status"] == "INCOMPATIBLE"
    assert res_app["automatic_merging_allowed"] is False


def test_compare_units_conditionally_compatible_and_modality_review():
    a = _verified_unit("ds_a/g1", parent_dataset="ds_a")
    b = _verified_unit("ds_b/g1", parent_dataset="ds_b")
    c = _verified_unit("ds_c/g1", parent_dataset="ds_c", feature_types=["spectral"])

    assert compat.compare_units(a, b)["status"] == "CONDITIONALLY_COMPATIBLE"
    review = compat.compare_units(a, c)
    assert review["status"] == "REVIEW"
    assert any("modalities" in reason for reason in review["reasons"])
    assert review["automatic_merging_allowed"] is False


def test_run_assessment_reads_registry_without_modifying_it(tmp_path, monkeypatch):
    registry_path = tmp_path / "registry.json"
    registry = {
        "project": "FruitSpoil",
        "datasets": {
            "alpha": _verified_unit("alpha"),
            "beta": _verified_unit("beta"),
        },
    }
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    digest_before = hashlib.sha256(registry_path.read_bytes()).hexdigest()
    monkeypatch.setattr(compat, "REGISTRY_PATH", registry_path)

    report = compat.run_assessment()

    assert hashlib.sha256(registry_path.read_bytes()).hexdigest() == digest_before
    assert report["source_dataset_count"] == 2
    assert report["comparison_unit_count"] == 2
    assert report["pairwise_comparison_count"] == 1
    assert report["automatic_merging_allowed"] is False


def test_run_assessment_errors_on_missing_or_malformed_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(compat, "REGISTRY_PATH", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        compat.run_assessment()

    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(compat, "REGISTRY_PATH", bad)
    with pytest.raises(json.JSONDecodeError):
        compat.run_assessment()
