
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    ALL_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "heart_disease_cleaned.csv"
)


def main():

    print("\n========== PREPROCESSING VERIFICATION ==========")

    # Load processed dataset.
    df = pd.read_csv(DATASET_PATH)

    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    # Temporary stratified split for verification.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nOriginal training shape:", X_train.shape)
    print("Original testing shape:", X_test.shape)

    # Fit preprocessing only on training data.
    preprocessor = build_preprocessor()

    X_train_transformed = preprocessor.fit_transform(X_train)

    # Apply the already-fitted transformations to test data.
    X_test_transformed = preprocessor.transform(X_test)

    print("\nTransformed training shape:", X_train_transformed.shape)
    print("Transformed testing shape:", X_test_transformed.shape)

    # Verify missing values were handled.
    assert not np.isnan(X_train_transformed).any()
    assert not np.isnan(X_test_transformed).any()

    # Verify all transformed values are finite.
    assert np.isfinite(X_train_transformed).all()
    assert np.isfinite(X_test_transformed).all()

    # Verify train and test feature dimensions match.
    assert X_train_transformed.shape[1] == X_test_transformed.shape[1]

    # Verify target distributions remain stratified.
    print("\nTraining target distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting target distribution:")
    print(y_test.value_counts().sort_index())

    print("\nAll preprocessing checks passed.")

    print("\n========== VERIFICATION COMPLETED ==========")


if __name__ == "__main__":
    main()
