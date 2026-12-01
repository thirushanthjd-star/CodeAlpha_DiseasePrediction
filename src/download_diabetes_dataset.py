
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "diabetes"
OUTPUT_FILE = OUTPUT_DIR / "diabetes.csv"


def download_dataset():
    print("\n========== DIABETES DATASET DOWNLOAD ==========\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Pima Indians Diabetes dataset from OpenML...")
    print("Dataset ID: 37")

    dataset = fetch_openml(
        data_id=37,
        as_frame=True,
        parser="auto",
    )

    features = dataset.data.copy()
    target = dataset.target.copy()

    if isinstance(target, pd.DataFrame):
        if target.shape[1] != 1:
            raise ValueError("Unexpected multiple target columns.")

        target = target.iloc[:, 0]

    target = target.astype(str).str.strip().str.lower()

    print("\nOriginal target categories:")
    print(target.value_counts(dropna=False))

    target_mapping = {
        "tested_negative": 0,
        "tested_positive": 1,
    }

    unknown_labels = set(target.dropna().unique()) - set(target_mapping)

    if unknown_labels:
        raise ValueError(
            f"Unexpected target labels: {unknown_labels}"
        )

    if target.isna().any():
        raise ValueError("Target contains missing values.")

    df = features.copy()
    df["target"] = target.map(target_mapping).astype(int)

    if len(df) != 768:
        raise ValueError(
            f"Expected 768 records, but received {len(df)}."
        )

    if len(df.columns) != 9:
        raise ValueError(
            f"Expected 8 features and 1 target, got {len(df.columns)} columns."
        )

    df.to_csv(OUTPUT_FILE, index=False)

    print("\n========== DOWNLOAD REPORT ==========")
    print(f"Records: {len(df)}")
    print(f"Input features: {len(df.columns) - 1}")
    print(f"Output file: {OUTPUT_FILE}")

    print("\nDataset columns:")
    print(list(df.columns))

    print("\nTarget distribution:")
    print(df["target"].value_counts().sort_index())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFirst five records:")
    print(df.head())

    print("\nDataset saved successfully.")


if __name__ == "__main__":
    download_dataset()
