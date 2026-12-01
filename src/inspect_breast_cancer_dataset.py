from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "breast_cancer"
    / "breast_cancer.csv"
)


def inspect_breast_cancer_dataset():

    print("\n========== BREAST CANCER DATASET INSPECTION ==========")

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    df = pd.read_csv(DATASET_FILE)

    feature_columns = [
        column
        for column in df.columns
        if column != "target"
    ]

    print("\n1. Dataset dimensions:")
    print("Records:", len(df))
    print("Features:", len(feature_columns))
    print("Total columns:", len(df.columns))

    print("\n2. Column data types:")
    print(df.dtypes.value_counts())

    print("\n3. Feature names:")
    for index, column in enumerate(feature_columns, start=1):
        print(f"{index:02d}. {column}")

    print("\n4. Target distribution:")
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

    print("\n5. Target percentages:")
    print(
        (
            df["target"]
            .value_counts(normalize=True)
            .sort_index()
            * 100
        ).rename(
            index={
                0: "Benign",
                1: "Malignant",
            }
        ).round(2)
    )

    print("\n6. Missing values:")
    print(df.isnull().sum().sum())

    print("\n7. Duplicate records:")
    print(df.duplicated().sum())

    print("\n8. Statistical summary:")
    print(df[feature_columns].describe().round(3).T)

    print("\n9. Feature value ranges:")
    for column in feature_columns:
        print(
            f"{column}: "
            f"min={df[column].min():.4f}, "
            f"max={df[column].max():.4f}"
        )

    print("\n10. Numeric feature validation:")

    if not all(
        pd.api.types.is_numeric_dtype(df[column])
        for column in feature_columns
    ):
        raise ValueError(
            "Non-numeric feature columns detected."
        )

    if not df[feature_columns].apply(
        lambda column: column.map(
            lambda value: pd.notna(value)
        )
    ).all().all():
        raise ValueError(
            "Missing or invalid feature values detected."
        )

    if not set(df["target"].unique()).issubset({0, 1}):
        raise ValueError(
            "Unexpected target labels detected."
        )

    print("All 30 features are numeric.")
    print("Target encoding is valid.")

    print("\n========== INSPECTION COMPLETED ==========")


if __name__ == "__main__":
    inspect_breast_cancer_dataset()