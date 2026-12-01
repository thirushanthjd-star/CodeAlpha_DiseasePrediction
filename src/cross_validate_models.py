from pathlib import Path

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data_split import load_dataset_split
from src.preprocessing import build_model_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIRECTORY = PROJECT_ROOT / "results" / "metrics"

RANDOM_STATE = 42
FOLDS = 5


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
            n_jobs=1,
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
            n_jobs=1,
        ),
    }


def cross_validate_models():
    print("\n========== CROSS-VALIDATION STARTED ==========")

    METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    # Cross-validation uses training data only.
    X_train, _, y_train, _ = load_dataset_split()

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

    for model_name, model in get_models().items():
        print("\n" + "=" * 55)
        print("Cross-validating:", model_name)
        print("=" * 55)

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

        result = {"model": model_name}

        for metric in scoring:
            values = scores[f"test_{metric}"]

            mean_score = values.mean()
            std_score = values.std()

            result[f"{metric}_mean"] = mean_score
            result[f"{metric}_std"] = std_score

            print(
                f"{metric.upper():10s}: "
                f"{mean_score:.4f} (+/- {std_score:.4f})"
            )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="roc_auc_mean",
        ascending=False,
    )

    output_path = METRICS_DIRECTORY / "cross_validation_results.csv"
    results_df.to_csv(output_path, index=False)

    print("\n========== CROSS-VALIDATION COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))

    print(f"\nResults saved to: {output_path}")
    print("\n========== CROSS-VALIDATION COMPLETED ==========")


if __name__ == "__main__":
    cross_validate_models()