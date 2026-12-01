
from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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
    PROJECT_ROOT / "data" / "processed" / "diabetes"
)

METRICS_DIRECTORY = (
    PROJECT_ROOT / "results" / "metrics" / "diabetes"
)

TRAIN_FILE = DATA_DIRECTORY / "diabetes_train.csv"

OUTPUT_FILE = (
    METRICS_DIRECTORY / "cross_validation_results.csv"
)

RANDOM_STATE = 42
FOLDS = 5


# ============================================================
# 2. DEFINE MODELS
# ============================================================

def get_diabetes_models():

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
            n_jobs=1,
        ),

        "Support Vector Machine": SVC(
            kernel="rbf",
            probability=True,
            random_state=RANDOM_STATE,
        ),
    }


# ============================================================
# 3. CROSS-VALIDATION
# ============================================================

def cross_validate_diabetes_models():

    print("\n========== DIABETES CROSS-VALIDATION STARTED ==========")

    METRICS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    train_df = pd.read_csv(TRAIN_FILE)

    X_train = train_df[ALL_FEATURES]
    y_train = train_df[TARGET_COLUMN]

    print("\nTraining records:", len(X_train))
    print("Cross-validation folds:", FOLDS)

    cv = StratifiedKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    results = []

    for model_name, model in get_diabetes_models().items():

        print("\n" + "=" * 60)
        print("Cross-validating:", model_name)
        print("=" * 60)

        pipeline = build_model_pipeline(model)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        result = {
            "model": model_name,
        }

        for metric in scoring:

            values = scores[f"test_{metric}"]

            mean_score = values.mean()
            std_score = values.std()

            result[f"{metric}_mean"] = mean_score
            result[f"{metric}_std"] = std_score

            print(
                f"{metric.upper():10s}: "
                f"{mean_score:.4f} "
                f"(+/- {std_score:.4f})"
            )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=[
            "roc_auc_mean",
            "f1_mean",
            "accuracy_mean",
        ],
        ascending=False,
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n========== CROSS-VALIDATION COMPARISON ==========")

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\nResults saved to:")
    print(OUTPUT_FILE)

    print("\n========== DIABETES CROSS-VALIDATION COMPLETED ==========")


if __name__ == "__main__":
    cross_validate_diabetes_models()
