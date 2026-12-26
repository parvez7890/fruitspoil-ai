"""Non-destructive structural and numerical dataset validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ID_COLUMN = "Unnamed: 0"


def validate_xy_pair(
    x_path: Path,
    y_path: Path,
) -> dict:
    """Validate a feature/label CSV pair without modifying either file."""

    result = {
        "features_file": str(x_path),
        "labels_file": str(y_path),
        "status": "PASS",
        "checks": {},
        "issues": [],
        "warnings": [],
    }

    try:
        x = pd.read_csv(x_path, low_memory=False)
        y = pd.read_csv(y_path, low_memory=False)
    except Exception as exc:
        result["status"] = "FAIL"
        result["issues"].append(f"CSV read error: {exc}")
        return result

    # Check 1: Feature and label row alignment
    row_aligned = len(x) == len(y)

    result["checks"]["row_alignment"] = {
        "passed": row_aligned,
        "feature_rows": len(x),
        "label_rows": len(y),
    }

    if not row_aligned:
        result["issues"].append("Feature and label row counts do not match.")

    # Check 2: Observation ID alignment
    if ID_COLUMN in x.columns and ID_COLUMN in y.columns:
        ids_match = x[ID_COLUMN].equals(y[ID_COLUMN])
        ids_unique = x[ID_COLUMN].is_unique and y[ID_COLUMN].is_unique

        result["checks"]["observation_id_alignment"] = {
            "passed": ids_match and ids_unique,
            "ids_match": ids_match,
            "ids_unique": ids_unique,
        }

        if not ids_match:
            result["issues"].append("Feature and label observation IDs do not match.")

        if not ids_unique:
            result["issues"].append("Duplicate observation IDs detected.")
    else:
        result["checks"]["observation_id_alignment"] = {
            "passed": False,
            "reason": "Observation ID column missing from X or Y.",
        }
        result["warnings"].append("Observation ID alignment could not be verified.")

    # Check 3: Empty files and columns
    nonempty = len(x) > 0 and len(y) > 0 and len(x.columns) > 0 and len(y.columns) > 0

    result["checks"]["nonempty"] = nonempty

    if not nonempty:
        result["issues"].append("Feature or label file is empty.")

    # Check 4: Missing values (index column is not a feature)
    feature_x = x.drop(columns=[ID_COLUMN]) if ID_COLUMN in x.columns else x
    feature_y = y.drop(columns=[ID_COLUMN]) if ID_COLUMN in y.columns else y
    missing = int(feature_x.isna().sum().sum() + feature_y.isna().sum().sum())

    result["checks"]["missing_values"] = {
        "passed": missing == 0,
        "missing_cells": missing,
    }

    if missing:
        result["warnings"].append(f"Found {missing} missing cells.")

    # Check 5: Numeric feature validation (exclude only the explicit index column)
    feature_x = x.drop(columns=[ID_COLUMN]) if ID_COLUMN in x.columns else x
    numeric_x = feature_x.apply(pd.to_numeric, errors="coerce")

    conversion_failures = int((numeric_x.isna() & feature_x.notna()).sum().sum())

    infinite_values = int(np.isinf(numeric_x.to_numpy(dtype=float)).sum())

    result["checks"]["numeric_features"] = {
        "passed": conversion_failures == 0 and infinite_values == 0,
        "conversion_failures": conversion_failures,
        "infinite_values": infinite_values,
    }

    if conversion_failures:
        result["warnings"].append("Some feature values could not be interpreted as numbers.")

    if infinite_values:
        result["issues"].append("Infinite feature values detected.")

    # Check 6: Label structure (exclude only the explicit index column)
    label_y = y.drop(columns=[ID_COLUMN]) if ID_COLUMN in y.columns else y
    label_values = label_y.stack().dropna()
    unique_labels = sorted(str(value) for value in label_values.unique())

    result["checks"]["labels"] = {
        "nonempty": len(label_values) > 0,
        "label_columns": len(label_y.columns),
        "unique_label_count": len(unique_labels),
        "unique_labels": unique_labels,
    }

    if len(label_values) == 0:
        result["issues"].append("No usable labels found.")

    # Final status
    if result["issues"]:
        result["status"] = "FAIL"

    elif result["warnings"]:
        result["status"] = "REVIEW"

    return result


def validate_bath_dataset(dataset_root: Path) -> dict:
    """Validate all original X/Y train/test pairs in the Bath dataset."""

    dataset_root = dataset_root.resolve()

    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)

    results = []

    for folder in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
        prefix = folder.name

        for split in ("train", "test"):
            x_path = folder / f"{prefix}_x_{split}.csv"
            y_path = folder / f"{prefix}_y_{split}.csv"

            if not x_path.exists() or not y_path.exists():
                results.append(
                    {
                        "dataset": prefix,
                        "split": split,
                        "status": "FAIL",
                        "issues": ["Feature/label file pair is incomplete."],
                    }
                )
                continue

            pair_result = validate_xy_pair(x_path, y_path)
            pair_result["dataset"] = prefix
            pair_result["split"] = split
            results.append(pair_result)

    return {
        "dataset_root": str(dataset_root),
        "pairs_checked": len(results),
        "passed": sum(r["status"] == "PASS" for r in results),
        "review": sum(r["status"] == "REVIEW" for r in results),
        "failed": sum(r["status"] == "FAIL" for r in results),
        "results": results,
    }
