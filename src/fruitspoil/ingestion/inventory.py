"""Dataset discovery and non-destructive CSV inventory."""

import hashlib
import json
from pathlib import Path

import pandas as pd


def calculate_sha256(path: Path) -> str:
    """Calculate a file's SHA-256 hash."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def inspect_csv(path: Path, root: Path) -> dict:
    """Inspect a CSV without changing its source file."""
    frame = pd.read_csv(path, low_memory=False)

    return {
        "file": str(path.relative_to(root)),
        "sha256": calculate_sha256(path),
        "rows": int(len(frame)),
        "columns_count": int(len(frame.columns)),
        "columns": [
            {
                "name": str(column),
                "dtype": str(frame[column].dtype),
                "missing": int(frame[column].isna().sum()),
                "unique_values": int(frame[column].nunique(dropna=True)),
            }
            for column in frame.columns
        ],
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "has_timestamp_column": any(
            str(column).strip().lower() in {"timestamp", "datetime", "date_time"}
            for column in frame.columns
        ),
    }


def inventory_dataset(data_root: Path) -> dict:
    """Inventory every CSV under a dataset directory."""
    data_root = data_root.resolve()

    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_root}")

    files = sorted(data_root.rglob("*.csv"))

    results = []
    errors = []

    for path in files:
        try:
            results.append(inspect_csv(path, data_root))
        except Exception as exc:
            errors.append(
                {
                    "file": str(path.relative_to(data_root)),
                    "error": str(exc),
                }
            )

    return {
        "dataset_root": str(data_root),
        "files_discovered": len(files),
        "files_inspected": len(results),
        "files_failed": len(errors),
        "datasets": results,
        "errors": errors,
    }


def save_inventory(report: dict, output_path: Path) -> None:
    """Save an inventory report as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
