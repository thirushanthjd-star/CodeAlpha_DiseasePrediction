from pathlib import Path
import time

import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data_split import load_dataset_split
from src.preprocessing import build_model_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = PROJECT_ROOT / "models"

RANDOM_STATE = 42


def get_models():
    return {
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

        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_models():
    print("\n========== MODEL TRAINING STARTED ==========")

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_dataset_split()

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    print("\nTraining target distribution:")
    print(y_train.value_counts().sort_index())

    training_results = []

    for model_name, model in get_models().items():
        print("\n" + "=" * 55)
        print(f"Training: {model_name}")
        print("=" * 55)

        start_time = time.perf_counter()

        pipeline = build_model_pipeline(model)
        pipeline.fit(X_train, y_train)

        elapsed_time = time.perf_counter() - start_time

        filename = model_name.lower().replace(" ", "_") + ".joblib"
        model_path = MODEL_DIRECTORY / filename

        joblib.dump(pipeline, model_path)

        training_results.append({
            "model": model_name,
            "training_time_seconds": round(elapsed_time, 3),
            "saved_file": filename,
        })

        print(f"Training completed in {elapsed_time:.3f} seconds.")
        print(f"Saved model: {model_path}")

    print("\n========== TRAINING SUMMARY ==========")

    for result in training_results:
        print(f"\nModel: {result['model']}")
        print("Training time:", result["training_time_seconds"], "seconds")
        print("Saved file:", result["saved_file"])

    print("\nAll five models trained successfully.")
    print("Test data has not been used for model fitting.")
    print("\n========== MODEL TRAINING COMPLETED ==========")


if __name__ == "__main__":
    train_models()