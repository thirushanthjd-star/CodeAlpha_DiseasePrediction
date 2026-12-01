
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "uci_heart_disease_source"
    / "processed.cleveland.data"
)

PROCESSED_DIRECTORY = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATASET_PATH = (
    PROCESSED_DIRECTORY / "heart_disease_cleaned.csv"
)

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

NUMERICAL_FEATURES = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

TARGET_COLUMN = "target"


# ============================================================
# 2. LOAD RAW DATASET
# ============================================================

def load_raw_dataset():

    if not RAW_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_DATASET_PATH}"
        )

    df = pd.read_csv(
        RAW_DATASET_PATH,
        header=None,
        names=COLUMNS,
        na_values=["?"],
        skipinitialspace=True,
    )

    print("Raw dataset loaded successfully.")

    return df


# ============================================================
# 3. VALIDATE DATASET STRUCTURE
# ============================================================

def validate_dataset(df):

    if df.shape != (303, 14):
        raise ValueError(
            f"Unexpected dataset shape: {df.shape}"
        )

    if df.columns.tolist() != COLUMNS:
        raise ValueError(
            "Dataset columns do not match the expected schema."
        )

    if df["num"].isnull().any():
        raise ValueError(
            "Target column contains missing values."
        )

    allowed_target_values = {0, 1, 2, 3, 4}

    observed_target_values = set(df["num"].unique())

    if not observed_target_values.issubset(
        allowed_target_values
    ):
        raise ValueError(
            "Unexpected values found in target column."
        )

    if df.duplicated().any():
        raise ValueError(
            "Duplicate records detected."
        )

    print("Dataset structure validation passed.")


# ============================================================
# 4. CONVERT TARGET
# ============================================================

def convert_target(df):

    df = df.copy()

    # Original target:
    # 0 = No disease
    # 1, 2, 3, 4 = Disease present

    df[TARGET_COLUMN] = (
        df["num"] > 0
    ).astype(int)

    # Remove original five-level target.
    df = df.drop(columns=["num"])

    print("Target converted into binary classification.")

    return df


# ============================================================
# 5. VALIDATE FEATURE COLUMNS
# ============================================================

def validate_features(df):

    expected_features = (
        NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    )

    expected_columns = expected_features + [TARGET_COLUMN]

    if set(df.columns) != set(expected_columns):
        raise ValueError(
            "Unexpected feature columns detected."
        )

    for column in NUMERICAL_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"{column} must be numeric."
            )

    for column in CATEGORICAL_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"{column} must be numeric."
            )

    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    print("Feature validation passed.")


# ============================================================
# 6. SAVE PROCESSED DATASET
# ============================================================

def save_processed_dataset(df):

    PROCESSED_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        PROCESSED_DATASET_PATH,
        index=False,
    )

    print(
        f"Processed dataset saved: {PROCESSED_DATASET_PATH}"
    )


# ============================================================
# 7. PRINT CLEANING REPORT
# ============================================================

def print_cleaning_report(df):

    print("\n========== DATA CLEANING REPORT ==========")

    print("\nDataset shape:")
    print(df.shape)

    print("\nNumerical features:")
    print(NUMERICAL_FEATURES)

    print("\nCategorical features:")
    print(CATEGORICAL_FEATURES)

    print("\nTarget distribution:")
    print(
        df[TARGET_COLUMN]
        .value_counts()
        .sort_index()
    )

    print("\nMissing values:")
    print(
        df.isnull()
        .sum()[df.isnull().sum() > 0]
    )

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nFinal dataset columns:")
    print(df.columns.tolist())

    print("\n========== CLEANING COMPLETED ==========")


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("Starting data cleaning and preparation...")

    df = load_raw_dataset()

    validate_dataset(df)

    df = convert_target(df)

    validate_features(df)

    save_processed_dataset(df)

    print_cleaning_report(df)


if __name__ == "__main__":
    main()
