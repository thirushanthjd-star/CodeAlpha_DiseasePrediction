
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    ALL_FEATURES,
    TARGET_COLUMN,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "heart_disease_cleaned.csv"
)

TEST_SIZE = 0.20
RANDOM_STATE = 42


def load_dataset_split():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_dataset_split()

    print("\n========== DATA SPLIT REPORT ==========")

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting target distribution:")
    print(y_test.value_counts().sort_index())

    print("\nData split completed.")
