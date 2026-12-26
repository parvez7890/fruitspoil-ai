import pandas as pd

from fruitspoil.preparation import bath_banana


def test_prepare_pair_writes_outputs_and_preserves_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(bath_banana, "DATA_ROOT", tmp_path / "processed")
    monkeypatch.setattr(bath_banana, "OUTPUT_ROOT", tmp_path / "prepared")
    dataset_dir = tmp_path / "processed" / "sample"
    dataset_dir.mkdir(parents=True)
    pd.DataFrame({"Unnamed: 0": [1, 2], "temp": [20.0, 21.0]}).to_csv(
        dataset_dir / "sample_x_train.csv", index=False
    )
    pd.DataFrame({"Unnamed: 0": [1, 2], "label": [1, 2]}).to_csv(
        dataset_dir / "sample_y_train.csv", index=False
    )

    result = bath_banana.prepare_pair("sample", "train")

    assert result["status"] == "PASS"
    assert result["observations"] == 2
    assert result["feature_count"] == 1
    assert result["labels"] == [1, 2]
    assert (tmp_path / "prepared" / "sample" / "X_train.csv").is_file()
    assert (tmp_path / "prepared" / "sample" / "y_train.csv").is_file()


def test_prepare_pair_missing_files_returns_review(tmp_path, monkeypatch):
    monkeypatch.setattr(bath_banana, "DATA_ROOT", tmp_path / "processed")
    (tmp_path / "processed" / "sample").mkdir(parents=True)

    result = bath_banana.prepare_pair("sample", "train")

    assert result["status"] == "REVIEW"
    assert result["reason"] == "Feature or label file missing"


def test_reexports_available_from_training_data():
    from fruitspoil.preparation.training_data import main, prepare_all, prepare_pair

    assert callable(prepare_pair)
    assert callable(prepare_all)
    assert callable(main)
