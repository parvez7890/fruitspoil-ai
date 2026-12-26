import hashlib
import json

import pandas as pd
import pytest

from fruitspoil.ingestion.inventory import (
    calculate_sha256,
    inspect_csv,
    inventory_dataset,
    save_inventory,
)


def test_calculate_sha256_matches_known_digest(tmp_path):
    csv_path = tmp_path / "sample.csv"
    payload = b"a,b\n1,2\n"
    csv_path.write_bytes(payload)

    assert calculate_sha256(csv_path) == hashlib.sha256(payload).hexdigest()


def test_inspect_csv_reports_metadata_missing_duplicates_and_timestamp(tmp_path):
    csv_path = tmp_path / "sub" / "readings.csv"
    csv_path.parent.mkdir()
    pd.DataFrame(
        {
            "Timestamp": ["2026-01-01T00:00:00Z", "2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"],
            "temp": [20.0, 20.0, None],
        }
    ).to_csv(csv_path, index=False)
    before = csv_path.read_bytes()

    info = inspect_csv(csv_path, tmp_path)

    assert info["file"].replace("\\", "/") == "sub/readings.csv"
    assert info["sha256"] == hashlib.sha256(before).hexdigest()
    assert info["rows"] == 3
    assert info["columns_count"] == 2
    assert info["missing_cells"] == 1
    assert info["duplicate_rows"] == 1
    assert info["has_timestamp_column"] is True
    assert csv_path.read_bytes() == before
    temp_col = next(col for col in info["columns"] if col["name"] == "temp")
    assert temp_col["missing"] == 1
    assert temp_col["unique_values"] == 1


def test_inspect_csv_detects_absence_of_timestamp_column(tmp_path):
    csv_path = tmp_path / "no_ts.csv"
    pd.DataFrame({"temp": [20.0, 21.0]}).to_csv(csv_path, index=False)

    info = inspect_csv(csv_path, tmp_path)

    assert info["has_timestamp_column"] is False


def test_inventory_dataset_ignores_non_csv_and_sorts_deterministically(tmp_path):
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    (tmp_path / "b.csv").write_text("col\n2\n", encoding="utf-8")
    (tmp_path / "a.csv").write_text("col\n1\n", encoding="utf-8")

    first = inventory_dataset(tmp_path)
    second = inventory_dataset(tmp_path)

    assert first == second
    assert first["files_discovered"] == 2
    assert first["files_inspected"] == 2
    assert first["files_failed"] == 0
    assert [item["file"] for item in first["datasets"]] == ["a.csv", "b.csv"]


def test_inventory_dataset_empty_directory(tmp_path):
    report = inventory_dataset(tmp_path)

    assert report["files_discovered"] == 0
    assert report["files_inspected"] == 0
    assert report["files_failed"] == 0
    assert report["datasets"] == []
    assert report["errors"] == []


def test_inventory_dataset_captures_malformed_csv_error_and_continues(tmp_path):
    (tmp_path / "bad.csv").write_bytes(b"")
    (tmp_path / "good.csv").write_text("x\n1\n", encoding="utf-8")

    report = inventory_dataset(tmp_path)

    assert report["files_discovered"] == 2
    assert report["files_inspected"] == 1
    assert report["files_failed"] == 1
    assert report["errors"][0]["file"] == "bad.csv"
    assert report["datasets"][0]["file"] == "good.csv"


def test_inventory_dataset_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset directory not found"):
        inventory_dataset(tmp_path / "does_not_exist")


def test_save_inventory_writes_valid_json(tmp_path):
    report = {"files_discovered": 0, "datasets": [], "errors": []}
    out = tmp_path / "nested" / "inventory.json"

    save_inventory(report, out)

    assert json.loads(out.read_text(encoding="utf-8")) == report
