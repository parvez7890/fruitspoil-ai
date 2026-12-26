"""Run a non-destructive dataset inventory."""

import argparse
from pathlib import Path

from fruitspoil.ingestion.inventory import (
    inventory_dataset,
    save_inventory,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inventory CSV datasets without modifying source files."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/public_sandbox"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/dataset_inventory.json"),
    )

    args = parser.parse_args()

    report = inventory_dataset(args.input)
    save_inventory(report, args.output)

    print(f"Files discovered: {report['files_discovered']}")
    print(f"Files inspected: {report['files_inspected']}")
    print(f"Files failed: {report['files_failed']}")
    print(f"Report saved: {args.output}")


if __name__ == "__main__":
    main()
