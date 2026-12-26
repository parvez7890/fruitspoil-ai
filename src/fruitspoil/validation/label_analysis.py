import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_ROOT = PROJECT_ROOT / "data" / "processed" / "bath_banana"

REPORT_ROOT = PROJECT_ROOT / "reports" / "label_analysis"

ID_COLUMN = "Unnamed: 0"


def analyze_label_file(file_path):
    data = pd.read_csv(file_path)

    label_columns = [column for column in data.columns if column != ID_COLUMN]

    if len(label_columns) != 1:
        raise ValueError(f"Expected one label column in {file_path.name}")

    label_column = label_columns[0]
    labels = data[label_column]

    counts = labels.value_counts(dropna=False).sort_index()
    percentages = labels.value_counts(normalize=True, dropna=False).sort_index() * 100

    distribution = []

    for label, count in counts.items():
        distribution.append(
            {
                "label": str(label),
                "count": int(count),
                "percentage": round(float(percentages[label]), 2),
            }
        )

    return {
        "file": file_path.name,
        "total_observations": len(data),
        "label_column": str(label_column),
        "unique_labels": int(labels.nunique()),
        "missing_labels": int(labels.isna().sum()),
        "distribution": distribution,
    }


def analyze_all_labels(data_root=DATA_ROOT):
    results = {}

    for dataset_folder in sorted(data_root.iterdir()):
        if not dataset_folder.is_dir():
            continue

        dataset_name = dataset_folder.name
        results[dataset_name] = {}

        for file_path in sorted(dataset_folder.glob("*_y_*.csv")):
            split_name = "train" if "_train" in file_path.name else "test"

            results[dataset_name][split_name] = analyze_label_file(file_path)

    return results


def save_report(report, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)


def main():
    print("FRUITSPOIL LABEL ANALYSIS")
    print("=" * 45)

    report = analyze_all_labels()

    for dataset, splits in report.items():
        print(f"\nDataset: {dataset}")

        for split, result in splits.items():
            print(f"\n  {split.upper()}")
            print(f"  Total observations: {result['total_observations']}")

            for item in result["distribution"]:
                print(
                    f"  Label {item['label']}: {item['count']} observations ({item['percentage']}%)"
                )

    output_path = REPORT_ROOT / "label_analysis.json"

    save_report(report, output_path)

    print("\nLABEL ANALYSIS COMPLETED")
    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
