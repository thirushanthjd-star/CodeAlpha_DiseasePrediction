from pathlib import Path

import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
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

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "breast_cancer"
)

OUTPUT_FILE = (
    OUTPUT_DIRECTORY
    / "cross_validation_results.csv"
)


def cross_validate_breast_cancer_models():

    print("\n========== BREAST CANCER CROSS-VALIDATION ==========")

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_df = pd.read_csv(TRAIN_FILE)

    X_train = train_df[ALL_FEATURES]
    y_train = train_df[TARGET_COLUMN]

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=5000,
            random_state=42,
        ),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
        ),

        "Support Vector Machine": SVC(
            probability=True,
            random_state=42,
        ),
    }

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = []

    print("\nTraining records:", len(X_train))
    print("Cross-validation folds:", 5)

    for model_name, classifier in models.items():

        print(f"\nEvaluating {model_name}...")

        pipeline = build_model_pipeline(classifier)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )

        result = {
            "model": model_name,
        }

        for metric in scoring:

            values = scores[f"test_{metric}"]

            result[f"{metric}_mean"] = values.mean()
            result[f"{metric}_std"] = values.std()

        results.append(result)

        print(
            "Accuracy:",
            round(result["accuracy_mean"], 4),
        )

        print(
            "F1-score:",
            round(result["f1_mean"], 4),
        )

        print(
            "ROC-AUC:",
            round(result["roc_auc_mean"], 4),
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="roc_auc_mean",
        ascending=False,
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\nCross-validation ranking:")
    print(
        results_df[
            [
                "model",
                "accuracy_mean",
                "precision_mean",
                "recall_mean",
                "f1_mean",
                "roc_auc_mean",
            ]
        ].to_string(index=False)
    )

    print("\nFull results saved:")
    print(OUTPUT_FILE)

    print("\n========== CROSS-VALIDATION COMPLETED ==========")


if __name__ == "__main__":
    cross_validate_breast_cancer_models()