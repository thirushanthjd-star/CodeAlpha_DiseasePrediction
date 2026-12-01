
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "diabetes"
    / "diabetes_cleaned.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "diabetes"
)

TRAIN_FILE = OUTPUT_DIR / "diabetes_train.csv"
TEST_FILE = OUTPUT_DIR / "diabetes_test.csv"

TARGET_COLUMN = "target"

TEST_SIZE = 0.20
RANDOM_STATE = 42


def split_diabetes_dataset():

    print("\n========== DIABETES DATA SPLITTING ==========\n")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if TARGET_COLUMN not in df.columns:
        raise ValueError("Target column is missing.")

    if df[TARGET_COLUMN].isnull().any():
        raise ValueError("Target contains missing values.")

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train

    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test

    train_df.to_csv(TRAIN_FILE, index=False)
    test_df.to_csv(TEST_FILE, index=False)

    print("========== SPLIT SUMMARY ==========")

    print(f"Original records: {len(df)}")
    print(f"Training records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")

    print("\nTraining target distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting target distribution:")
    print(y_test.value_counts().sort_index())

    print("\nTraining target percentages:")
    print((y_train.value_counts(normalize=True) * 100).round(2))

    print("\nTesting target percentages:")
    print((y_test.value_counts(normalize=True) * 100).round(2))

    print("\nMissing values in training data:")
    print(X_train.isnull().sum())

    print("\nMissing values in testing data:")
    print(X_test.isnull().sum())

    print("\nTraining dataset saved:")
    print(TRAIN_FILE)

    print("\nTesting dataset saved:")
    print(TEST_FILE)

    print("\n========== SPLITTING COMPLETED ==========")


if __name__ == "__main__":
    split_diabetes_dataset()
