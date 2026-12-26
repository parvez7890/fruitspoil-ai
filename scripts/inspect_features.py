from pathlib import Path

import pandas as pd

root = Path("data/processed/bath_banana")

for folder in sorted(root.iterdir()):
    if not folder.is_dir():
        continue

    path = folder / f"{folder.name}_x_train.csv"

    if not path.exists():
        continue

    data = pd.read_csv(path)

    print("\n" + "=" * 60)
    print(f"DATASET: {folder.name}")
    print(f"SHAPE: {data.shape}")
    print("=" * 60)

    print("\nCOLUMN TYPES:")
    print(data.dtypes.to_string())

    print("\nUNIQUE VALUES PER COLUMN:")
    print(data.nunique().to_string())

    print("\nBASIC STATISTICS:")
    print(data.describe().to_string())
