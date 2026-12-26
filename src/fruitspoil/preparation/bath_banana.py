"""Bath Banana dataset-specific CSV preparation helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = PROJECT_ROOT / "data" / "processed" / "bath_banana"
OUTPUT_ROOT = PROJECT_ROOT / "data" / "prepared" / "bath_banana"
REPORT_ROOT = PROJECT_ROOT / "reports" / "preparation"

ID_COLUMN = "Unnamed: 0"


def prepare_pair(dataset_name: str, split: str) -> dict:
    dataset_dir = DATA_ROOT / dataset_name

    x_path = dataset_dir / f"{dataset_name}_x_{split}.csv"
    y_path = dataset_dir / f"{dataset_name}_y_{split}.csv"

    if not x_path.exists() or not y_path.exists():
        return {
            "dataset": dataset_name,
            "split": split,
            "status": "REVIEW",
            "reason": "Feature or label file missing",
        }
    x = pd.read_csv(x_path)
    y = pd.read_csv(y_path)

    if x.empty or y.empty:
        raise ValueError(f"{dataset_name}/{split}: Empty input file")

    if len(x) != len(y):
        raise ValueError(f"{dataset_name}/{split}: X/Y row count mismatch")

    x_ids = None
    y_ids = None

    if ID_COLUMN in x.columns and ID_COLUMN in y.columns:
        x_ids = x[ID_COLUMN]
        y_ids = y[ID_COLUMN]

        if not x_ids.equals(y_ids):
            raise ValueError(f"{dataset_name}/{split}: Observation IDs mismatch")

        if x_ids.duplicated().any():
            raise ValueError(f"{dataset_name}/{split}: Duplicate observation IDs")

        x = x.drop(columns=[ID_COLUMN])
        y = y.drop(columns=[ID_COLUMN])

    if y.shape[1] != 1:
        raise ValueError(f"{dataset_name}/{split}: Expected one label column, found {y.shape[1]}")

    y = y.iloc[:, 0]

    if y.isna().any():
        raise ValueError(f"{dataset_name}/{split}: Missing labels")

    if not all(pd.api.types.is_numeric_dtype(x[col]) for col in x.columns):
        raise ValueError(f"{dataset_name}/{split}: Non-numeric feature columns")

    x = x.replace([np.inf, -np.inf], np.nan)

    if x.isna().any().any():
        raise ValueError(f"{dataset_name}/{split}: Missing or infinite feature values")

    if x.shape[1] == 0:
        raise ValueError(f"{dataset_name}/{split}: No usable features")

    output_dir = OUTPUT_ROOT / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    x_output = output_dir / f"X_{split}.csv"
    y_output = output_dir / f"y_{split}.csv"

    try:
        feature_file = str(x_output.relative_to(PROJECT_ROOT))
        label_file = str(y_output.relative_to(PROJECT_ROOT))
    except ValueError:
        feature_file = str(x_output)
        label_file = str(y_output)

    x.to_csv(x_output, index=False)
    y.to_frame(name="label").to_csv(y_output, index=False)

    return {
        "dataset": dataset_name,
        "split": split,
        "status": "PASS",
        "observations": len(x),
        "feature_count": x.shape[1],
        "label_count": int(y.nunique()),
        "labels": sorted(y.unique().tolist()),
        "ids_verified": x_ids is not None,
        "feature_file": feature_file,
        "label_file": label_file,
    }


def prepare_all() -> dict:
    reports = []

    for dataset_dir in sorted(DATA_ROOT.iterdir()):
        if not dataset_dir.is_dir():
            continue

        for split in ("train", "test"):
            reports.append(prepare_pair(dataset_dir.name, split))

    return {
        "project": "FruitSpoil",
        "source": "Bath Banana Sensor Dataset",
        "purpose": "Experimental ripeness classification",
        "results": reports,
        "successful_splits": sum(result["status"] == "PASS" for result in reports),
        "total_splits": len(reports),
        "automatic_imputation": False,
        "original_train_test_splits_preserved": True,
    }


def main() -> None:
    report = prepare_all()

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_ROOT / "preparation_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("TRAINING DATA PREPARATION COMPLETED")
    print(f"Successful splits: {report['successful_splits']}")
    print(f"Total splits: {report['total_splits']}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
