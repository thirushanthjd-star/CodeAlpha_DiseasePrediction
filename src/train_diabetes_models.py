
from pathlib import Path
import time

import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from src.diabetes_preprocessing import (
    ALL_FEATURES,
    TARGET_COLUMN,
    build_model_pipeline,
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "diabetes"
)

MODEL_DIRECTORY = (
    PROJECT_ROOT
    / "models"
    / "diabetes"
)

TRAIN_FILE = DATA_DIRECTORY / "diabetes_train.csv"
TEST_FILE = DATA_DIRECTORY / "diabetes_test.csv"

RANDOM_STATE = 42


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_diabetes_split():

    import pandas as pd

    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        raise FileNotFoundError(
            "Diabetes training or testing dataset not found."
        )

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df[ALL_FEATURES]
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df[ALL_FEATURES]
    y_test = test_df[TARGET_COLUMN]

    return X_train, X_test, y_train, y_test


# ============================================================
# 3. DEFINE MACHINE LEARNING MODELS
# ============================================================

def get_diabetes_models():

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Support Vector Machine": SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE,
        ),
    }

    return models


# ============================================================
# 4. TRAIN AND SAVE MODELS
# ============================================================

def train_diabetes_models():

    print("\n========== DIABETES MODEL TRAINING STARTED ==========")

    MODEL_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    X_train, X_test, y_train, y_test = load_diabetes_split()

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nTraining target distribution:")
    print(y_train.value_counts().sort_index())

    models = get_diabetes_models()

    training_results = []

    for model_name, model in models.items():

        print("\n" + "=" * 60)
        print(f"Training: {model_name}")
        print("=" * 60)

        start_time = time.perf_counter()

        pipeline = build_model_pipeline(model)

        pipeline.fit(X_train, y_train)

        elapsed_time = time.perf_counter() - start_time

        filename = (
            model_name.lower()
            .replace(" ", "_")
            + ".joblib"
        )

        model_path = MODEL_DIRECTORY / filename

        joblib.dump(
            pipeline,
            model_path,
        )

        training_results.append({
            "model": model_name,
            "training_time_seconds": round(elapsed_time, 3),
            "saved_file": filename,
        })

        print(
            f"Training completed in {elapsed_time:.3f} seconds."
        )

        print(f"Saved model: {model_path}")

    print("\n========== TRAINING SUMMARY ==========")

    for result in training_results:

        print(f"\nModel: {result['model']}")

        print(
            "Training time:",
            result["training_time_seconds"],
            "seconds",
        )

        print("Saved file:", result["saved_file"])

    print("\nAll four Diabetes models trained successfully.")

    print("Test dataset was not used for model fitting.")

    print("\n========== DIABETES TRAINING COMPLETED ==========")


# ============================================================
# 5. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    train_diabetes_models()
