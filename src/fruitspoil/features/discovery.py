import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_ROOT = PROJECT_ROOT / "data" / "processed" / "bath_banana"

REPORT_ROOT = PROJECT_ROOT / "reports" / "feature_discovery"

ID_COLUMN = "Unnamed: 0"

NEAR_CONSTANT_THRESHOLD = 0.99
CORRELATION_THRESHOLD = 0.95

SUSPICIOUS_VALUE = 5.877472e-39


def infer_feature_family(column):
    """Infer a feature family from its column name."""

    name = column.lower()

    if name.startswith(("temp", "press", "humid")):
        return "environmental"

    if name.startswith(("tgs", "sgp")):
        return "gas"

    if name.startswith("sp"):
        return "spectral"

    return "unknown"


def inspect_dataset(dataset_folder):
    """Discover feature characteristics in one training dataset."""

    dataset_name = dataset_folder.name

    x_path = dataset_folder / f"{dataset_name}_x_train.csv"

    if not x_path.exists():
        return None

    data = pd.read_csv(x_path)

    # Keep identifiers out of feature analysis.
    identifier_present = ID_COLUMN in data.columns

    feature_data = data.drop(columns=[ID_COLUMN]) if identifier_present else data.copy()

    try:
        source_file = str(x_path.relative_to(PROJECT_ROOT))
    except ValueError:
        source_file = str(x_path)

    report = {
        "dataset": dataset_name,
        "source_file": source_file,
        "rows": int(len(data)),
        "total_columns": int(len(data.columns)),
        "identifier_present": identifier_present,
        "feature_count": int(len(feature_data.columns)),
        "feature_families": {},
        "features": {},
        "constant_features": [],
        "near_constant_features": [],
        "suspicious_value_occurrences": {},
        "high_correlation_pairs": [],
    }

    # Feature-family counts
    for column in feature_data.columns:
        family = infer_feature_family(column)

        report["feature_families"][family] = report["feature_families"].get(family, 0) + 1

    numeric_data = feature_data.select_dtypes(include="number")

    report["non_numeric_columns"] = [
        column for column in feature_data.columns if column not in numeric_data.columns
    ]

    # Individual feature analysis
    for column in numeric_data.columns:
        series = numeric_data[column]

        non_missing = series.dropna()

        unique_count = int(series.nunique(dropna=True))

        dominant_share = (
            float(non_missing.value_counts(normalize=True).iloc[0])
            if len(non_missing) > 0
            else None
        )

        stats = series.describe()

        report["features"][column] = {
            "family": infer_feature_family(column),
            "dtype": str(series.dtype),
            "missing_values": int(series.isna().sum()),
            "infinite_values": int(np.isinf(series).sum()),
            "unique_values": unique_count,
            "uniqueness_ratio": (
                float(unique_count / len(non_missing)) if len(non_missing) > 0 else None
            ),
            "dominant_value_share": dominant_share,
            "statistics": {
                key: (float(value) if pd.notna(value) else None) for key, value in stats.items()
            },
        }

        # Constant feature detection
        if unique_count <= 1:
            report["constant_features"].append(column)

        # Near-constant feature detection
        elif dominant_share is not None and dominant_share >= NEAR_CONSTANT_THRESHOLD:
            report["near_constant_features"].append(
                {
                    "column": column,
                    "dominant_value_share": dominant_share,
                }
            )

        # Investigate suspicious tiny values.
        suspicious_count = int((series == SUSPICIOUS_VALUE).sum())

        if suspicious_count > 0:
            report["suspicious_value_occurrences"][column] = suspicious_count

    # High-correlation pairs (exploratory only)
    if len(numeric_data.columns) >= 2:
        correlation = numeric_data.corr(method="pearson")

        columns = list(correlation.columns)

        for i, first in enumerate(columns):
            for second in columns[i + 1 :]:
                value = correlation.loc[first, second]

                if pd.notna(value) and abs(value) >= CORRELATION_THRESHOLD:
                    report["high_correlation_pairs"].append(
                        {
                            "feature_1": first,
                            "feature_2": second,
                            "correlation": float(value),
                        }
                    )

    return report


def discover_features(data_root=DATA_ROOT):
    """Run feature discovery independently on every dataset."""

    results = []

    for folder in sorted(data_root.iterdir()):
        if not folder.is_dir():
            continue

        result = inspect_dataset(folder)

        if result is not None:
            results.append(result)

    return {
        "project": "FruitSpoil",
        "analysis": "Exploratory feature discovery",
        "data_scope": "Training splits only",
        "identifier_excluded_from_features": ID_COLUMN,
        "near_constant_threshold": NEAR_CONSTANT_THRESHOLD,
        "correlation_threshold": CORRELATION_THRESHOLD,
        "datasets": results,
    }


def save_report(report, output_path):
    """Save discovery results as JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )


def main():

    print("\nFRUITSPOIL FEATURE DISCOVERY")
    print("=" * 45)

    report = discover_features()

    output_path = REPORT_ROOT / "feature_discovery.json"

    save_report(report, output_path)

    for dataset in report["datasets"]:
        print(f"\nDataset: {dataset['dataset']}")
        print(f"Features: {dataset['feature_count']}")

        print(
            "Constant features:",
            dataset["constant_features"],
        )

        print(
            "Near-constant features:",
            len(dataset["near_constant_features"]),
        )

        print(
            "High-correlation pairs:",
            len(dataset["high_correlation_pairs"]),
        )

        print(
            "Suspicious-value columns:",
            len(dataset["suspicious_value_occurrences"]),
        )

    print("\n" + "=" * 45)
    print("FEATURE DISCOVERY COMPLETED")
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
