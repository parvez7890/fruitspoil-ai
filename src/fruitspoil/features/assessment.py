import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_ROOT = PROJECT_ROOT / "data" / "processed" / "bath_banana"
REPORT_ROOT = PROJECT_ROOT / "reports" / "feature_assessment"

ID_COLUMN = "Unnamed: 0"


def clean_json_values(value):
    """Convert NumPy/Pandas values into strict JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): clean_json_values(item) for key, item in value.items()}

    if isinstance(value, list):
        return [clean_json_values(item) for item in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, np.bool_):
        return bool(value)

    if pd.isna(value):
        return None

    return value


def summarize_feature(feature, labels):
    """Calculate descriptive statistics for one feature."""

    numeric = pd.to_numeric(feature, errors="coerce")

    conversion_failures = int((feature.notna() & numeric.isna()).sum())

    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    grouped = (
        pd.DataFrame(
            {
                "feature": numeric,
                "label": labels,
            }
        )
        .groupby("label", dropna=False)["feature"]
        .agg(
            count="count",
            mean="mean",
            std="std",
            median="median",
            minimum="min",
            q25=lambda values: values.quantile(0.25),
            q75=lambda values: values.quantile(0.75),
            maximum="max",
        )
        .round(6)
    )

    return {
        "data_quality": {
            "missing_values": int(numeric.isna().sum()),
            "conversion_failures": conversion_failures,
            "infinite_values": int(np.isinf(pd.to_numeric(feature, errors="coerce")).sum()),
            "unique_values": int(numeric.nunique()),
        },
        "overall_statistics": {
            "mean": numeric.mean(),
            "std": numeric.std(),
            "median": numeric.median(),
            "minimum": numeric.min(),
            "q25": numeric.quantile(0.25),
            "q75": numeric.quantile(0.75),
            "maximum": numeric.max(),
        },
        "label_group_statistics": grouped.to_dict(orient="index"),
    }


def assess_dataset(dataset_folder):
    dataset_path = DATA_ROOT / dataset_folder

    x_path = dataset_path / f"{dataset_folder}_x_train.csv"
    y_path = dataset_path / f"{dataset_folder}_y_train.csv"

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Training X/Y files missing for {dataset_folder}")

    x = pd.read_csv(x_path)
    y = pd.read_csv(y_path)

    if len(x) != len(y):
        raise ValueError(f"X/Y row count mismatch in {dataset_folder}")

    if ID_COLUMN not in x.columns or ID_COLUMN not in y.columns:
        raise ValueError(f"Observation IDs missing in {dataset_folder}")

    if not x[ID_COLUMN].equals(y[ID_COLUMN]):
        raise ValueError(f"Observation IDs do not match in {dataset_folder}")

    if x[ID_COLUMN].duplicated().any():
        raise ValueError(f"Duplicate observation IDs in {dataset_folder}")

    x = x.drop(columns=[ID_COLUMN])
    y = y.drop(columns=[ID_COLUMN])

    if len(y.columns) != 1:
        raise ValueError(f"Expected one label column in {dataset_folder}")

    labels = y.iloc[:, 0]

    if labels.isna().any():
        raise ValueError(f"Missing labels found in {dataset_folder}")

    results = {
        "dataset": dataset_folder,
        "training_rows": len(x),
        "label_distribution": (labels.value_counts().sort_index().to_dict()),
        "feature_count": len(x.columns),
        "features": {},
    }

    for column in x.columns:
        results["features"][column] = summarize_feature(
            x[column],
            labels,
        )

    return clean_json_values(results)


def assess_all_datasets():
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Dataset directory not found: {DATA_ROOT}")

    reports = {}

    for dataset_folder in sorted(path.name for path in DATA_ROOT.iterdir() if path.is_dir()):
        reports[dataset_folder] = assess_dataset(dataset_folder)

    return reports


def main():
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    report = assess_all_datasets()

    output_path = REPORT_ROOT / "feature_assessment.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("FEATURE ASSESSMENT COMPLETED")
    print(f"Datasets analysed: {len(report)}")

    for name, dataset in report.items():
        print(f"{name}: {dataset['training_rows']} rows, {dataset['feature_count']} features")

    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
