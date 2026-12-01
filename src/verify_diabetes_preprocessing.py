
from pathlib import Path

import pandas as pd

from sklearn.linear_model import LogisticRegression

from src.diabetes_preprocessing import (
    ALL_FEATURES,
    build_model_pipeline,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "diabetes"
    / "diabetes_train.csv"
)

TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "diabetes"
    / "diabetes_test.csv"
)

TARGET_COLUMN = "target"


def verify_preprocessing():

    print("\n========== DIABETES PREPROCESSING VERIFICATION ==========")

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df[ALL_FEATURES]
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df[ALL_FEATURES]

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nBuilding preprocessing pipeline...")

    pipeline = build_model_pipeline(
        LogisticRegression(max_iter=2000)
    )

    print("\nFitting pipeline using training data only...")

    pipeline.fit(X_train, y_train)

    preprocessor = pipeline.named_steps["preprocessor"]

    X_train_transformed = preprocessor.transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    print("\n========== VERIFICATION RESULTS ==========")

    print("Expected features:", len(ALL_FEATURES))
    print("Training transformed shape:", X_train_transformed.shape)
    print("Testing transformed shape:", X_test_transformed.shape)

    print(
        "\nMissing values after training transformation:",
        pd.isna(X_train_transformed).sum(),
    )

    print(
        "Missing values after testing transformation:",
        pd.isna(X_test_transformed).sum(),
    )

    if X_train_transformed.shape[1] != len(ALL_FEATURES):
        raise ValueError("Unexpected training feature count.")

    if X_test_transformed.shape[1] != len(ALL_FEATURES):
        raise ValueError("Unexpected testing feature count.")

    if pd.isna(X_train_transformed).any():
        raise ValueError("Training data still contains missing values.")

    if pd.isna(X_test_transformed).any():
        raise ValueError("Testing data still contains missing values.")

    print("\nPreprocessing verification successful.")
    print("No missing values remain after transformation.")
    print("Test data was transformed without fitting on it.")

    print("\n========== VERIFICATION COMPLETED ==========")


if __name__ == "__main__":
    verify_preprocessing()
