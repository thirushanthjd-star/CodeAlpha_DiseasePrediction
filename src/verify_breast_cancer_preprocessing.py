from pathlib import Path

import pandas as pd

from src.breast_cancer_preprocessing import (
    ALL_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "breast_cancer"
    / "breast_cancer_train.csv"
)

TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "breast_cancer"
    / "breast_cancer_test.csv"
)


def verify_breast_cancer_preprocessing():

    print("\n========== BREAST CANCER PREPROCESSING VERIFICATION ==========")

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df[ALL_FEATURES]
    X_test = test_df[ALL_FEATURES]

    y_train = train_df[TARGET_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    print("\n1. Dataset dimensions:")
    print("Training:", X_train.shape)
    print("Testing:", X_test.shape)

    print("\n2. Target dimensions:")
    print("Training:", y_train.shape)
    print("Testing:", y_test.shape)

    preprocessor = build_preprocessor()

    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    print("\n3. Transformed dimensions:")
    print("Training:", X_train_transformed.shape)
    print("Testing:", X_test_transformed.shape)

    print("\n4. Missing values after preprocessing:")
    print("Training:", pd.isna(X_train_transformed).sum())
    print("Testing:", pd.isna(X_test_transformed).sum())

    print("\n5. Scaled training feature means (first 5):")
    print(X_train_transformed.mean(axis=0)[:5].round(4))

    print("\n6. Scaled training feature standard deviations (first 5):")
    print(X_train_transformed.std(axis=0)[:5].round(4))

    if X_train_transformed.shape != (455, 30):
        raise ValueError("Unexpected training transformation shape.")

    if X_test_transformed.shape != (114, 30):
        raise ValueError("Unexpected testing transformation shape.")

    if pd.isna(X_train_transformed).any():
        raise ValueError("Missing values remain in training data.")

    if pd.isna(X_test_transformed).any():
        raise ValueError("Missing values remain in testing data.")

    print("\nAll preprocessing checks passed.")
    print("\n========== VERIFICATION COMPLETED ==========")


if __name__ == "__main__":
    verify_breast_cancer_preprocessing()