from pathlib import Path

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from src.breast_cancer_preprocessing import (
    ALL_FEATURES,
    TARGET_COLUMN,
    build_model_pipeline,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "breast_cancer"
    / "breast_cancer_train.csv"
)

MODEL_DIRECTORY = (
    PROJECT_ROOT
    / "models"
    / "breast_cancer"
)


def train_breast_cancer_models():

    print("\n========== BREAST CANCER MODEL TRAINING ==========")

    MODEL_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_df = pd.read_csv(TRAIN_FILE)

    X_train = train_df[ALL_FEATURES]
    y_train = train_df[TARGET_COLUMN]

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=5000,
            random_state=42,
        ),

        "decision_tree": DecisionTreeClassifier(
            random_state=42,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),

        "support_vector_machine": SVC(
            probability=True,
            random_state=42,
        ),
    }

    print("\nTraining records:", len(X_train))
    print("Input features:", len(ALL_FEATURES))

    print("\nTraining models...")

    for model_name, classifier in models.items():

        print(f"\nTraining {model_name}...")

        pipeline = build_model_pipeline(classifier)

        pipeline.fit(
            X_train,
            y_train,
        )

        model_path = (
            MODEL_DIRECTORY
            / f"{model_name}.joblib"
        )

        joblib.dump(
            pipeline,
            model_path,
        )

        print("Training completed.")
        print("Saved:", model_path)

    print("\n========== MODEL TRAINING COMPLETED ==========")


if __name__ == "__main__":
    train_breast_cancer_models()