import numpy as np
import pandas as pd

from fruitspoil.validation.dataset_validator import validate_bath_dataset, validate_xy_pair


def test_index_column_excluded_from_labels_and_numeric_checks(tmp_path):
    x_path = tmp_path / "sample_x_train.csv"
    y_path = tmp_path / "sample_y_train.csv"
    pd.DataFrame(
        {
            "Unnamed: 0": ["row_a", "row_b", "row_c"],
            "temp": [20.0, 21.5, 22.0],
        }
    ).to_csv(x_path, index=False)
    pd.DataFrame(
        {
            "Unnamed: 0": ["row_a", "row_b", "row_c"],
            "label": [1, 2, 1],
        }
    ).to_csv(y_path, index=False)

    result = validate_xy_pair(x_path, y_path)

    assert result["status"] == "PASS"
    assert result["checks"]["observation_id_alignment"]["passed"] is True
    assert result["checks"]["numeric_features"] == {
        "passed": True,
        "conversion_failures": 0,
        "infinite_values": 0,
    }
    assert result["checks"]["labels"] == {
        "nonempty": True,
        "label_columns": 1,
        "unique_label_count": 2,
        "unique_labels": ["1", "2"],
    }


def test_other_unnamed_columns_are_not_blindly_discarded(tmp_path):
    x_path = tmp_path / "sample_x_train.csv"
    y_path = tmp_path / "sample_y_train.csv"
    pd.DataFrame(
        {
            "Unnamed: 0": [0, 1],
            "Unnamed: 1": [np.inf, 2.0],
        }
    ).to_csv(x_path, index=False)
    pd.DataFrame(
        {
            "Unnamed: 0": [0, 1],
            "Unnamed: 1": [1, 2],
        }
    ).to_csv(y_path, index=False)

    result = validate_xy_pair(x_path, y_path)

    assert result["status"] == "FAIL"
    assert result["checks"]["numeric_features"]["infinite_values"] == 1
    assert result["checks"]["labels"]["label_columns"] == 1
    assert result["checks"]["labels"]["unique_labels"] == ["1", "2"]


def test_non_numeric_feature_still_triggers_review_while_id_excluded(tmp_path):
    x_path = tmp_path / "sample_x_train.csv"
    y_path = tmp_path / "sample_y_train.csv"
    pd.DataFrame(
        {
            "Unnamed: 0": ["id_1", "id_2"],
            "sensor": ["bad", "1.5"],
        }
    ).to_csv(x_path, index=False)
    pd.DataFrame(
        {
            "Unnamed: 0": ["id_1", "id_2"],
            "label": [1, 2],
        }
    ).to_csv(y_path, index=False)

    result = validate_xy_pair(x_path, y_path)

    assert result["status"] == "REVIEW"
    assert result["checks"]["numeric_features"]["conversion_failures"] == 1
    assert result["checks"]["labels"]["unique_labels"] == ["1", "2"]


def test_only_index_column_in_labels_fails_as_no_usable_labels(tmp_path):
    x_path = tmp_path / "sample_x_train.csv"
    y_path = tmp_path / "sample_y_train.csv"
    pd.DataFrame({"Unnamed: 0": [1, 2], "temp": [20.0, 21.0]}).to_csv(x_path, index=False)
    pd.DataFrame({"Unnamed: 0": [1, 2]}).to_csv(y_path, index=False)

    result = validate_xy_pair(x_path, y_path)

    assert result["status"] == "FAIL"
    assert result["checks"]["labels"]["nonempty"] is False
    assert result["checks"]["labels"]["label_columns"] == 0
    assert "No usable labels found." in result["issues"]


def test_original_csv_files_are_not_modified(tmp_path):
    x_path = tmp_path / "sample_x_train.csv"
    y_path = tmp_path / "sample_y_train.csv"
    pd.DataFrame({"Unnamed: 0": [1, 2], "temp": [20.0, 21.0]}).to_csv(x_path, index=False)
    pd.DataFrame({"Unnamed: 0": [1, 2], "label": [1, 2]}).to_csv(y_path, index=False)
    x_before = x_path.read_bytes()
    y_before = y_path.read_bytes()

    validate_xy_pair(x_path, y_path)

    assert x_path.read_bytes() == x_before
    assert y_path.read_bytes() == y_before


def test_validate_bath_dataset_uses_lowercase_pairs_and_flags_incomplete(tmp_path):
    complete = tmp_path / "alpha"
    complete.mkdir()
    for split in ("train", "test"):
        pd.DataFrame({"Unnamed: 0": [1, 2], "temp": [20.0, 21.0]}).to_csv(
            complete / f"alpha_x_{split}.csv", index=False
        )
        pd.DataFrame({"Unnamed: 0": [1, 2], "label": [1, 2]}).to_csv(
            complete / f"alpha_y_{split}.csv", index=False
        )
    incomplete = tmp_path / "beta"
    incomplete.mkdir()

    summary = validate_bath_dataset(tmp_path)

    assert summary["pairs_checked"] == 4
    assert summary["passed"] == 2
    assert summary["failed"] == 2


def test_missing_values_excludes_index_column(tmp_path):
    x_path = tmp_path / "sample_x_train.csv"
    y_path = tmp_path / "sample_y_train.csv"
    pd.DataFrame(
        {
            "Unnamed: 0": [1, None, 3],
            "temp": [20.0, 21.5, 22.0],
        }
    ).to_csv(x_path, index=False)
    pd.DataFrame(
        {
            "Unnamed: 0": [1, 2, 3],
            "label": [1, 2, 1],
        }
    ).to_csv(y_path, index=False)

    result = validate_xy_pair(x_path, y_path)

    assert result["checks"]["missing_values"]["missing_cells"] == 0
