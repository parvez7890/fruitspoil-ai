"""Run dataset validation and save a JSON report."""

import argparse
import json
from pathlib import Path

from fruitspoil.validation.dataset_validator import (
    validate_bath_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the Bath banana research dataset.")

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/public_sandbox/bath_banana"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/bath_validation.json"),
    )

    args = parser.parse_args()

    report = validate_bath_dataset(args.input)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Pairs checked: {report['pairs_checked']}")
    print(f"Passed: {report['passed']}")
    print(f"Review: {report['review']}")
    print(f"Failed: {report['failed']}")
    print(f"Report saved: {args.output}")


if __name__ == "__main__":
    main()
