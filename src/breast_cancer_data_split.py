from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "breast_cancer"
    / "breast_cancer.csv"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "breast_cancer"
)

TRAIN_FILE = OUTPUT_DIRECTORY / "breast_cancer_train.csv"
TEST_FILE = OUTPUT_DIRECTORY / "breast_cancer_test.csv"

TARGET_COLUMN = "target"
TEST_SIZE = 0.20
RANDOM_STATE = 42


def split_breast_cancer_dataset():

    print("\n========== BREAST CANCER DATA SPLITTING ==========")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if TARGET_COLUMN not in df.columns:
        raise ValueError("Target column is missing.")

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

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_df.to_csv(
        TRAIN_FILE,
        index=False,
    )

    test_df.to_csv(
        TEST_FILE,
        index=False,
    )

    print("\nDataset splitting information:")
    print("Original records:", len(df))
    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Input features:", len(X.columns))
    print("Test size:", TEST_SIZE)
    print("Random state:", RANDOM_STATE)

    print("\nTraining target distribution:")
    print(
        train_df[TARGET_COLUMN]
        .value_counts()
        .sort_index()
        .rename(
            index={
                0: "Benign",
                1: "Malignant",
            }
        )
    )

    print("\nTesting target distribution:")
    print(
        test_df[TARGET_COLUMN]
        .value_counts()
        .sort_index()
        .rename(
            index={
                0: "Benign",
                1: "Malignant",
            }
        )
    )

    print("\nSaved files:")
    print(TRAIN_FILE)
    print(TEST_FILE)

    print("\n========== DATA SPLITTING COMPLETED ==========")


if __name__ == "__main__":
    split_breast_cancer_dataset()