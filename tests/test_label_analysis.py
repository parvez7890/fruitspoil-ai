import json

import pandas as pd
import pytest

from fruitspoil.validation.label_analysis import (
    analyze_all_labels,
    analyze_label_file,
    save_report,
)


def test_analyze_label_file_excludes_index_column_and_computes_distribution(tmp_path):
    label_path = tmp_path / "ds_y_train.csv"
    pd.DataFrame(
        {
            "Unnamed: 0": [100, 101, 102, 103],
            "label": [1, 2, 1, 1],
        }
    ).to_csv(label_path, index=False)

    result = analyze_label_file(label_path)

    assert result["file"] == "ds_y_train.csv"
    assert result["total_observations"] == 4
    assert result["label_column"] == "label"
    assert result["unique_labels"] == 2
    assert result["missing_labels"] == 0
    assert result["distribution"] == [
        {"label": "1", "count": 3, "percentage": 75.0},
        {"label": "2", "count": 1, "percentage": 25.0},
    ]


def test_analyze_label_file_reports_missing_labels(tmp_path):
    label_path = tmp_path / "ds_y_train.csv"
    pd.DataFrame({"Unnamed: 0": [1, 2, 3, 4], "label": ["a", "b", None, "a"]}).to_csv(
        label_path, index=False
    )

    result = analyze_label_file(label_path)

    assert result["total_observations"] == 4
    assert result["unique_labels"] == 2
    assert result["missing_labels"] == 1
    assert sum(item["count"] for item in result["distribution"]) == 4


def test_analyze_label_file_handles_empty_rows(tmp_path):
    label_path = tmp_path / "ds_y_train.csv"
    label_path.write_text("Unnamed: 0,label\n", encoding="utf-8")

    result = analyze_label_file(label_path)

    assert result["total_observations"] == 0
    assert result["unique_labels"] == 0
    assert result["missing_labels"] == 0
    assert result["distribution"] == []


def test_analyze_label_file_rejects_multiple_or_zero_label_columns(tmp_path):
    multi = tmp_path / "multi_y_train.csv"
    pd.DataFrame({"Unnamed: 0": [1], "label_a": [1], "label_b": [2]}).to_csv(multi, index=False)
    with pytest.raises(ValueError, match="Expected one label column"):
        analyze_label_file(multi)

    only_id = tmp_path / "id_only_y_train.csv"
    pd.DataFrame({"Unnamed: 0": [1]}).to_csv(only_id, index=False)
    with pytest.raises(ValueError, match="Expected one label column"):
        analyze_label_file(only_id)


def test_analyze_all_labels_maps_train_and_test_splits(tmp_path):
    ds = tmp_path / "alpha"
    ds.mkdir()
    pd.DataFrame({"Unnamed: 0": [1, 2], "label": [1, 2]}).to_csv(
        ds / "alpha_y_train.csv", index=False
    )
    pd.DataFrame({"Unnamed: 0": [3], "label": [2]}).to_csv(ds / "alpha_y_test.csv", index=False)

    report = analyze_all_labels(data_root=tmp_path)

    assert set(report) == {"alpha"}
    assert set(report["alpha"]) == {"train", "test"}
    assert report["alpha"]["train"]["total_observations"] == 2
    assert report["alpha"]["test"]["total_observations"] == 1


def test_save_report_writes_json(tmp_path):
    report = {"alpha": {"train": {"total_observations": 2}}}
    out = tmp_path / "nested" / "label_analysis.json"

    save_report(report, out)

    assert json.loads(out.read_text(encoding="utf-8")) == report
