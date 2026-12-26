"""Run the Bath dataset cleaning pipeline."""

import argparse
from pathlib import Path

from fruitspoil.cleaning.cleaner import (
    clean_bath_dataset,
    save_cleaning_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create cleaned copies of the Bath dataset.")

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/public_sandbox/bath_banana"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/bath_banana"),
    )

    args = parser.parse_args()

    report = clean_bath_dataset(args.input, args.output)

    report_path = Path("reports/bath_cleaning.json")
    save_cleaning_report(report, report_path)

    print(f"Files processed: {report['files_processed']}")
    print(f"Files missing: {report['files_missing']}")
    print(f"Files failed: {report['files_failed']}")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
