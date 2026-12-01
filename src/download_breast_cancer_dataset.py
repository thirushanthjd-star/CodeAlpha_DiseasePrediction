
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "breast_cancer"
)

OUTPUT_FILE = OUTPUT_DIRECTORY / "breast_cancer.csv"


def download_breast_cancer_dataset():

    print("\n========== BREAST CANCER DATASET PREPARATION ==========")

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset = load_breast_cancer(as_frame=True)

    df = dataset.data.copy()

    # sklearn encoding:
    # 0 = malignant
    # 1 = benign
    #
    # Our project encoding:
    # 0 = benign
    # 1 = malignant

    df["target"] = (
        dataset.target == 0
    ).astype(int)

    print("\nDataset information:")

    print("Dataset name: Breast Cancer Wisconsin (Diagnostic)")
    print("Original records:", len(df))
    print("Input features:", len(dataset.feature_names))
    print("Total columns:", len(df.columns))

    print("\nTarget distribution:")
    print(
        df["target"]
        .value_counts()
        .sort_index()
        .rename(
            index={
                0: "Benign",
                1: "Malignant",
            }
        )
    )

    print("\nChecking missing values:")
    print(df.isnull().sum().sum())

    print("\nChecking duplicate records:")
    print(df.duplicated().sum())

    if len(df) != 569:
        raise ValueError(
            f"Expected 569 records, found {len(df)}."
        )

    if len(dataset.feature_names) != 30:
        raise ValueError(
            "Expected exactly 30 input features."
        )

    if df.isnull().any().any():
        raise ValueError(
            "Unexpected missing values detected."
        )

    if df.duplicated().any():
        raise ValueError(
            "Duplicate records detected."
        )

    if not set(df["target"].unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nFirst five records:")
    print(df.head())

    print("\nDataset saved successfully:")
    print(OUTPUT_FILE)

    print("\n========== DATASET PREPARATION COMPLETED ==========")


if __name__ == "__main__":
    download_breast_cancer_dataset()
