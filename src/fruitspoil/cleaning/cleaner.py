"""Non-destructive CSV cleaning with transformation logs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def clean_csv(
    input_path: Path,
    output_path: Path,
) -> dict:
    """Create a cleaned CSV copy and record every transformation."""

    frame = pd.read_csv(input_path, low_memory=False)
    original_rows = len(frame)

    log = {
        "source_file": str(input_path),
        "output_file": str(output_path),
        "original_rows": original_rows,
        "original_columns": len(frame.columns),
        "transformations": [],
        "warnings": [],
    }

    # 1. Convert columns to numeric only when every
    # non-missing value can be converted safely.
    for column in frame.columns:
        if not (
            pd.api.types.is_object_dtype(frame[column])
            or pd.api.types.is_string_dtype(frame[column])
        ):
            continue

        original = frame[column]
        converted = pd.to_numeric(original, errors="coerce")

        conversion_failures = int((converted.isna() & original.notna()).sum())

        if conversion_failures == 0 and original.notna().any():
            frame[column] = converted

            log["transformations"].append(
                {
                    "operation": "numeric_type_conversion",
                    "column": str(column),
                }
            )

    # 2. Replace positive and negative infinity with missing values.
    numeric_columns = frame.select_dtypes(include="number").columns
    infinite_counts = {}

    for column in numeric_columns:
        count = int(np.isinf(frame[column]).sum())

        if count:
            infinite_counts[str(column)] = count
            frame[column] = frame[column].replace(
                [np.inf, -np.inf],
                np.nan,
            )

    if infinite_counts:
        log["transformations"].append(
            {
                "operation": "replace_infinity_with_missing",
                "counts_by_column": infinite_counts,
            }
        )

    # 3. Preserve missing values and record them.
    missing_counts = {
        str(column): int(count) for column, count in frame.isna().sum().items() if count > 0
    }

    if missing_counts:
        log["warnings"].append(
            {
                "type": "missing_values",
                "counts_by_column": missing_counts,
                "action": "Preserved; no imputation performed.",
            }
        )

    # 4. Detect duplicates, but never delete them automatically.
    duplicate_count = int(frame.duplicated().sum())

    if duplicate_count:
        log["warnings"].append(
            {
                "type": "duplicate_rows",
                "count": duplicate_count,
                "action": "Preserved for review.",
            }
        )

    # 5. Save the processed copy.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)

    log["output_rows"] = len(frame)
    log["output_columns"] = len(frame.columns)
    log["rows_removed"] = original_rows - len(frame)

    return log


def clean_bath_dataset(
    dataset_root: Path,
    output_root: Path,
) -> dict:
    """Clean Bath X/Y train/test files without mixing partitions."""

    dataset_root = dataset_root.resolve()
    output_root = output_root.resolve()

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    results = []

    for folder in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
        prefix = folder.name
        output_folder = output_root / prefix

        for split in ("train", "test"):
            for kind in ("x", "y"):
                filename = f"{prefix}_{kind}_{split}.csv"
                input_path = folder / filename

                if not input_path.exists():
                    results.append(
                        {
                            "file": filename,
                            "status": "MISSING",
                        }
                    )
                    continue

                output_path = output_folder / filename

                try:
                    log = clean_csv(input_path, output_path)
                    log["dataset"] = prefix
                    log["split"] = split
                    log["kind"] = kind
                    log["status"] = "PASS"
                    results.append(log)

                except Exception as exc:
                    results.append(
                        {
                            "file": filename,
                            "dataset": prefix,
                            "split": split,
                            "kind": kind,
                            "status": "FAIL",
                            "error": str(exc),
                        }
                    )

    return {
        "source_root": str(dataset_root),
        "output_root": str(output_root),
        "files_processed": sum(item["status"] == "PASS" for item in results),
        "files_missing": sum(item["status"] == "MISSING" for item in results),
        "files_failed": sum(item["status"] == "FAIL" for item in results),
        "results": results,
    }


def save_cleaning_report(report: dict, output_path: Path) -> None:
    """Save the cleaning transformation report as JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
