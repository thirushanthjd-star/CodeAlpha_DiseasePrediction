
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "diabetes"
    / "diabetes.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "diabetes"
)

OUTPUT_FILE = OUTPUT_DIR / "diabetes_cleaned.csv"

EXPECTED_FEATURES = [
    "preg",
    "plas",
    "pres",
    "skin",
    "insu",
    "mass",
    "pedi",
    "age",
]

TARGET_COLUMN = "target"

ZERO_AS_MISSING_FEATURES = [
    "plas",
    "pres",
    "skin",
    "insu",
    "mass",
]


def clean_diabetes_dataset():

    print("\n========== DIABETES DATA CLEANING ==========\n")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {INPUT_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    print(f"Original records: {len(df)}")

    expected_columns = EXPECTED_FEATURES + [TARGET_COLUMN]

    if list(df.columns) != expected_columns:
        raise ValueError(
            "Dataset columns do not match the expected structure."
        )

    if len(df) != 768:
        raise ValueError(
            f"Expected 768 records, found {len(df)}."
        )

    if df.isnull().any().any():
        raise ValueError(
            "Raw dataset already contains missing values."
        )

    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only binary values 0 and 1."
        )

    if df.duplicated().any():
        raise ValueError(
            "Duplicate records detected. Investigate before cleaning."
        )

    print("\nZero values before cleaning:")

    for column in ZERO_AS_MISSING_FEATURES:
        print(f"{column}: {(df[column] == 0).sum()}")

    print("\nConverting invalid zero measurements to NaN...")

    for column in ZERO_AS_MISSING_FEATURES:
        df[column] = df[column].replace(0, float("nan"))

    print("\n========== CLEANING REPORT ==========")

    print(f"Records retained: {len(df)}")
    print(f"Input features: {len(EXPECTED_FEATURES)}")

    print("\nMissing values after cleaning:")

    print(df.isnull().sum())

    print("\nMissing value percentages:")

    print(
        (df.isnull().mean() * 100).round(2)
    )

    print("\nTarget distribution:")

    print(df[TARGET_COLUMN].value_counts().sort_index())

    print("\nChecking remaining zero values:")

    for column in EXPECTED_FEATURES:
        print(f"{column}: {(df[column] == 0).sum()}")

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nProcessed dataset saved:")
    print(OUTPUT_FILE)

    print("\n========== CLEANING COMPLETED ==========")


if __name__ == "__main__":
    clean_diabetes_dataset()
