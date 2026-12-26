import json

import pandas as pd
import pytest

from fruitspoil.cleaning.cleaner import (
    clean_bath_dataset,
    clean_csv,
    save_cleaning_report,
)


def test_clean_csv_replaces_infinities_and_preserves_mixed_columns(tmp_path):
    src = tmp_path / "raw.csv"
    dst = tmp_path / "out" / "clean.csv"
    src.write_text(
        "id,num_str,mixed,inf_col,label\n1,10,abc,inf,1\n2,20.5,30,-inf,2\n",
        encoding="utf-8",
    )
    src_bytes = src.read_bytes()

    log = clean_csv(src, dst)

    assert dst.is_file()
    assert src.read_bytes() == src_bytes
    assert log["original_rows"] == 2
    assert log["output_rows"] == 2
    assert log["rows_removed"] == 0
    ops = [item["operation"] for item in log["transformations"]]
    assert "replace_infinity_with_missing" in ops
    cleaned = pd.read_csv(dst)
    assert list(cleaned["num_str"]) == [10.0, 20.5]
    assert list(cleaned["mixed"]) == ["abc", "30"]
    assert list(cleaned["label"]) == [1, 2]
    assert cleaned["inf_col"].isna().all()


def test_clean_csv_converts_object_dtype_numeric_column(tmp_path, monkeypatch):
    src = tmp_path / "raw.csv"
    dst = tmp_path / "clean.csv"
    src.write_text("id,num_str\n1,10\n2,20.5\n", encoding="utf-8")

    # Force object dtype to exercise cleaner.py's is_object_dtype() conversion branch,
    # since pandas 3.x infers string columns as StringDtype instead of object dtype.
    real_read_csv = pd.read_csv
    monkeypatch.setattr(
        "fruitspoil.cleaning.cleaner.pd.read_csv",
        lambda path, **kwargs: real_read_csv(path, dtype={"num_str": object}, **kwargs),
    )

    log = clean_csv(src, dst)

    assert log["transformations"] == [{"operation": "numeric_type_conversion", "column": "num_str"}]
    assert list(real_read_csv(dst)["num_str"]) == [10.0, 20.5]


def test_clean_csv_preserves_missing_values_and_duplicates_with_warnings(tmp_path):
    src = tmp_path / "raw.csv"
    dst = tmp_path / "clean.csv"
    pd.DataFrame({"temp": [20.0, 20.0, None], "label": [1, 1, 2]}).to_csv(src, index=False)

    log = clean_csv(src, dst)

    warning_types = {w["type"] for w in log["warnings"]}
    assert warning_types == {"missing_values", "duplicate_rows"}
    assert log["rows_removed"] == 0
    cleaned = pd.read_csv(dst)
    assert len(cleaned) == 3
    assert cleaned["temp"].isna().sum() == 1
    assert cleaned.duplicated().sum() == 1


def test_clean_csv_handles_header_only_empty_csv(tmp_path):
    src = tmp_path / "empty_rows.csv"
    dst = tmp_path / "clean.csv"
    src.write_text("temp,label\n", encoding="utf-8")

    log = clean_csv(src, dst)

    assert log["original_rows"] == 0
    assert log["output_rows"] == 0
    assert log["rows_removed"] == 0
    assert list(pd.read_csv(dst).columns) == ["temp", "label"]


def test_clean_csv_raises_on_malformed_empty_file(tmp_path):
    src = tmp_path / "blank.csv"
    src.write_bytes(b"")

    with pytest.raises(pd.errors.EmptyDataError):
        clean_csv(src, tmp_path / "clean.csv")


def test_clean_bath_dataset_tracks_pass_missing_and_fail_without_mixing_splits(tmp_path):
    in_root = tmp_path / "raw"
    out_root = tmp_path / "processed"
    folder = in_root / "ds"
    folder.mkdir(parents=True)
    pd.DataFrame({"Unnamed: 0": [1, 2], "temp": [20.0, 21.0]}).to_csv(
        folder / "ds_x_train.csv", index=False
    )
    pd.DataFrame({"Unnamed: 0": [1, 2], "label": [1, 2]}).to_csv(
        folder / "ds_y_train.csv", index=False
    )
    (folder / "ds_x_test.csv").write_bytes(b"")
    # ds_y_test.csv intentionally omitted

    report = clean_bath_dataset(in_root, out_root)

    assert report["files_processed"] == 2
    assert report["files_failed"] == 1
    assert report["files_missing"] == 1
    assert (out_root / "ds" / "ds_x_train.csv").is_file()
    assert (out_root / "ds" / "ds_y_train.csv").is_file()
    assert not (out_root / "ds" / "ds_x_test.csv").exists()


def test_clean_bath_dataset_missing_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        clean_bath_dataset(tmp_path / "missing", tmp_path / "out")


def test_save_cleaning_report_writes_json(tmp_path):
    report = {"files_processed": 1, "results": []}
    out = tmp_path / "reports" / "clean.json"

    save_cleaning_report(report, out)

    assert json.loads(out.read_text(encoding="utf-8")) == report


def test_clean_csv_converts_string_dtype_numeric_column(tmp_path, monkeypatch):
    src = tmp_path / "raw.csv"
    dst = tmp_path / "clean.csv"
    src.write_text("id,num_str\n1,10\n2,20.5\n", encoding="utf-8")

    real_read_csv = pd.read_csv
    monkeypatch.setattr(
        "fruitspoil.cleaning.cleaner.pd.read_csv",
        lambda path, **kwargs: real_read_csv(path, dtype={"num_str": "string"}, **kwargs),
    )

    log = clean_csv(src, dst)

    assert log["transformations"] == [{"operation": "numeric_type_conversion", "column": "num_str"}]
    assert list(real_read_csv(dst)["num_str"]) == [10.0, 20.5]
