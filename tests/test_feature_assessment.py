from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fruitspoil.features import assessment


def _write_sample_dataset(root: Path, name: str) -> tuple[Path, Path]:
    folder = root / name
    folder.mkdir(parents=True)
    x_path = folder / f"{name}_x_train.csv"
    y_path = folder / f"{name}_y_train.csv"
    pd.DataFrame(
        {
            "Unnamed: 0": [10, 20, 30],
            "temp": [20.0, 21.0, 22.0],
        }
    ).to_csv(x_path, index=False)
    pd.DataFrame(
        {
            "Unnamed: 0": [10, 20, 30],
            "label": [1, 2, 1],
        }
    ).to_csv(y_path, index=False)
    return x_path, y_path


def test_assess_dataset_uses_exact_lowercase_filenames(tmp_path, monkeypatch):
    dataset_name = "SampleSet"
    _write_sample_dataset(tmp_path, dataset_name)
    monkeypatch.setattr(assessment, "DATA_ROOT", tmp_path)

    requested_names: list[str] = []
    real_read_csv = pd.read_csv

    def tracking_read_csv(path, *args, **kwargs):
        requested_names.append(Path(path).name)
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(assessment.pd, "read_csv", tracking_read_csv)

    result = assessment.assess_dataset(dataset_name)

    actual_entries = {p.name for p in (tmp_path / dataset_name).iterdir()}
    assert requested_names == [f"{dataset_name}_x_train.csv", f"{dataset_name}_y_train.csv"]
    assert set(requested_names).issubset(actual_entries)
    assert result["dataset"] == dataset_name
    assert result["training_rows"] == 3
    assert result["feature_count"] == 1
    assert result["label_distribution"] == {"1": 2, "2": 1}
    assert "temp" in result["features"]


def test_assess_all_datasets_discovers_arbitrary_dataset_names(tmp_path, monkeypatch):
    _write_sample_dataset(tmp_path, "alpha_sensor")
    _write_sample_dataset(tmp_path, "BetaMix")
    monkeypatch.setattr(assessment, "DATA_ROOT", tmp_path)

    reports = assessment.assess_all_datasets()

    assert set(reports) == {"alpha_sensor", "BetaMix"}
    assert reports["alpha_sensor"]["training_rows"] == 3
    assert reports["BetaMix"]["training_rows"] == 3


def test_assess_dataset_rejects_missing_lowercase_files(tmp_path, monkeypatch):
    folder = tmp_path / "incomplete"
    folder.mkdir()
    monkeypatch.setattr(assessment, "DATA_ROOT", tmp_path)

    with pytest.raises(FileNotFoundError, match="incomplete"):
        assessment.assess_dataset("incomplete")


def test_assess_dataset_rejects_row_mismatch_and_invalid_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(assessment, "DATA_ROOT", tmp_path)
    mismatch = tmp_path / "mismatch"
    mismatch.mkdir()
    pd.DataFrame({"Unnamed: 0": [1, 2], "temp": [20.0, 21.0]}).to_csv(
        mismatch / "mismatch_x_train.csv", index=False
    )
    pd.DataFrame({"Unnamed: 0": [1], "label": [1]}).to_csv(
        mismatch / "mismatch_y_train.csv", index=False
    )
    with pytest.raises(ValueError, match="row count mismatch"):
        assessment.assess_dataset("mismatch")

    dup = tmp_path / "dup"
    dup.mkdir()
    pd.DataFrame({"Unnamed: 0": [1, 1], "temp": [20.0, 21.0]}).to_csv(
        dup / "dup_x_train.csv", index=False
    )
    pd.DataFrame({"Unnamed: 0": [1, 1], "label": [1, 2]}).to_csv(
        dup / "dup_y_train.csv", index=False
    )
    with pytest.raises(ValueError, match="Duplicate observation IDs"):
        assessment.assess_dataset("dup")


def test_assess_dataset_rejects_missing_labels_and_multiple_label_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(assessment, "DATA_ROOT", tmp_path)
    missing_lbl = tmp_path / "missing_lbl"
    missing_lbl.mkdir()
    pd.DataFrame({"Unnamed: 0": [1, 2], "temp": [20.0, 21.0]}).to_csv(
        missing_lbl / "missing_lbl_x_train.csv", index=False
    )
    pd.DataFrame({"Unnamed: 0": [1, 2], "label": [1, None]}).to_csv(
        missing_lbl / "missing_lbl_y_train.csv", index=False
    )
    with pytest.raises(ValueError, match="Missing labels"):
        assessment.assess_dataset("missing_lbl")

    multi = tmp_path / "multi"
    multi.mkdir()
    pd.DataFrame({"Unnamed: 0": [1], "temp": [20.0]}).to_csv(
        multi / "multi_x_train.csv", index=False
    )
    pd.DataFrame({"Unnamed: 0": [1], "a": [1], "b": [2]}).to_csv(
        multi / "multi_y_train.csv", index=False
    )
    with pytest.raises(ValueError, match="Expected one label column"):
        assessment.assess_dataset("multi")


def test_assess_dataset_handles_header_only_empty_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(assessment, "DATA_ROOT", tmp_path)
    folder = tmp_path / "empty_ds"
    folder.mkdir()
    (folder / "empty_ds_x_train.csv").write_text("Unnamed: 0,temp\n", encoding="utf-8")
    (folder / "empty_ds_y_train.csv").write_text("Unnamed: 0,label\n", encoding="utf-8")

    result = assessment.assess_dataset("empty_ds")

    assert result["training_rows"] == 0
    assert result["feature_count"] == 1
    assert result["label_distribution"] == {}
    assert result["features"]["temp"]["overall_statistics"]["mean"] is None


def test_summarize_feature_tracks_conversion_failures_and_infinities():
    feature = pd.Series(["10.0", "bad", "inf", None])
    labels = pd.Series([1, 1, 2, 2])

    summary = assessment.summarize_feature(feature, labels)

    assert summary["data_quality"]["conversion_failures"] == 1
    assert summary["data_quality"]["infinite_values"] == 1
    assert summary["data_quality"]["missing_values"] == 3
    assert summary["data_quality"]["unique_values"] == 1


def test_clean_json_values_converts_non_finite_and_numpy_types():
    payload = {
        np.int64(1): [np.int32(2), np.float64(3.5), np.float64("inf"), np.bool_(True), np.nan]
    }

    assert assessment.clean_json_values(payload) == {"1": [2, 3.5, None, True, None]}


def test_assess_all_datasets_is_deterministic_and_rejects_missing_root(tmp_path, monkeypatch):
    monkeypatch.setattr(assessment, "DATA_ROOT", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="Dataset directory not found"):
        assessment.assess_all_datasets()

    _write_sample_dataset(tmp_path, "DetSet")
    monkeypatch.setattr(assessment, "DATA_ROOT", tmp_path)
    assert assessment.assess_all_datasets() == assessment.assess_all_datasets()
