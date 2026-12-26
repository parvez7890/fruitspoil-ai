import json

import pandas as pd

from fruitspoil.features import discovery


def test_infer_feature_family_classifies_known_and_unknown_prefixes():
    assert discovery.infer_feature_family("Temp_1") == "environmental"
    assert discovery.infer_feature_family("humidity") == "environmental"
    assert discovery.infer_feature_family("press_hpa") == "environmental"
    assert discovery.infer_feature_family("TGS2602") == "gas"
    assert discovery.infer_feature_family("sgp30_tvoc") == "gas"
    assert discovery.infer_feature_family("SP_415") == "spectral"
    assert discovery.infer_feature_family("custom_col") == "unknown"


def test_inspect_dataset_identifies_numeric_non_numeric_constant_and_correlations(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(discovery, "PROJECT_ROOT", tmp_path)
    folder = tmp_path / "sample"
    folder.mkdir()
    pd.DataFrame(
        {
            "Unnamed: 0": [1, 2, 3, 4],
            "temp": [10.0, 20.0, 30.0, 40.0],
            "press": [20.0, 40.0, 60.0, 80.0],
            "tgs_const": [5.0, 5.0, 5.0, 5.0],
            "sp_missing": [1.0, None, 10.0, 2.0],
            "note": ["a", "b", "c", "d"],
        }
    ).to_csv(folder / "sample_x_train.csv", index=False)

    report = discovery.inspect_dataset(folder)

    assert report["dataset"] == "sample"
    assert report["identifier_present"] is True
    assert report["rows"] == 4
    assert report["total_columns"] == 6
    assert report["feature_count"] == 5
    assert "Unnamed: 0" not in report["features"]
    assert report["non_numeric_columns"] == ["note"]
    assert report["constant_features"] == ["tgs_const"]
    assert report["features"]["sp_missing"]["missing_values"] == 1
    assert report["feature_families"] == {
        "environmental": 2,
        "gas": 1,
        "spectral": 1,
        "unknown": 1,
    }
    assert len(report["high_correlation_pairs"]) == 1
    pair = report["high_correlation_pairs"][0]
    assert {pair["feature_1"], pair["feature_2"]} == {"temp", "press"}


def test_inspect_dataset_returns_none_when_x_train_missing(tmp_path):
    folder = tmp_path / "empty_folder"
    folder.mkdir()

    assert discovery.inspect_dataset(folder) is None


def test_inspect_dataset_handles_header_only_empty_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "PROJECT_ROOT", tmp_path)
    folder = tmp_path / "empty_rows"
    folder.mkdir()
    (folder / "empty_rows_x_train.csv").write_text("Unnamed: 0,temp\n", encoding="utf-8")

    report = discovery.inspect_dataset(folder)

    assert report["rows"] == 0
    assert report["feature_count"] == 1
    assert report["non_numeric_columns"] == ["temp"]
    assert report["features"] == {}
    assert report["constant_features"] == []


def test_discover_features_reports_all_datasets_independently(tmp_path, monkeypatch):
    monkeypatch.setattr(discovery, "PROJECT_ROOT", tmp_path)
    for name, col in (("alpha", "temp"), ("beta", "sgp_1")):
        folder = tmp_path / name
        folder.mkdir()
        pd.DataFrame({"Unnamed: 0": [1, 2], col: [1.0, 2.0]}).to_csv(
            folder / f"{name}_x_train.csv", index=False
        )

    summary = discovery.discover_features(data_root=tmp_path)

    assert summary["data_scope"] == "Training splits only"
    assert [item["dataset"] for item in summary["datasets"]] == ["alpha", "beta"]


def test_save_report_writes_strict_json(tmp_path):
    out = tmp_path / "nested" / "discovery.json"
    payload = {"datasets": []}

    discovery.save_report(payload, out)

    assert json.loads(out.read_text(encoding="utf-8")) == payload


def test_inspect_dataset_supports_path_outside_project_root(tmp_path):
    folder = tmp_path / "external" / "sample"
    folder.mkdir(parents=True)
    pd.DataFrame({"Unnamed: 0": [1, 2], "temp": [1.0, 2.0]}).to_csv(
        folder / "sample_x_train.csv", index=False
    )

    report = discovery.inspect_dataset(folder)

    assert report is not None
    assert report["dataset"] == "sample"
    assert "sample_x_train.csv" in report["source_file"]
