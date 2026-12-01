from pathlib import Path
import json

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIRECTORY = PROJECT_ROOT / "models"
METRICS_DIRECTORY = PROJECT_ROOT / "results" / "metrics"

CROSS_VALIDATION_FILE = (
    METRICS_DIRECTORY / "cross_validation_results.csv"
)

TEST_EVALUATION_FILE = (
    METRICS_DIRECTORY / "model_evaluation.csv"
)

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Support Vector Machine": "support_vector_machine.joblib",
    "XGBoost": "xgboost.joblib",
}


def select_and_save_model():
    print("\n========== MODEL SELECTION STARTED ==========")

    if not CROSS_VALIDATION_FILE.exists():
        raise FileNotFoundError(CROSS_VALIDATION_FILE)

    if not TEST_EVALUATION_FILE.exists():
        raise FileNotFoundError(TEST_EVALUATION_FILE)

    cv_results = pd.read_csv(CROSS_VALIDATION_FILE)
    test_results = pd.read_csv(TEST_EVALUATION_FILE)

    # Ensure every expected model was included in both evaluations.
    expected_models = set(MODEL_FILES)

    cv_models = set(cv_results["model"])
    test_models = set(test_results["model"])

    if not expected_models.issubset(cv_models):
        raise ValueError(
            "Cross-validation results are incomplete. "
            "Run cross_validate_models again."
        )

    if not expected_models.issubset(test_models):
        raise ValueError(
            "Test evaluation results are incomplete. "
            "Run evaluate_models again."
        )

    cv_results = cv_results.sort_values(
        by=["roc_auc_mean", "f1_mean", "accuracy_mean"],
        ascending=False,
    )

    selected_name = cv_results.iloc[0]["model"]

    print("\nCross-validation ranking:")
    print(
        cv_results[
            ["model", "roc_auc_mean", "f1_mean", "accuracy_mean"]
        ].to_string(index=False)
    )

    print("\nSelected model:", selected_name)

    original_model_file = MODEL_FILES[selected_name]
    original_model_path = MODEL_DIRECTORY / original_model_file

    if not original_model_path.exists():
        raise FileNotFoundError(original_model_path)

    selected_pipeline = joblib.load(original_model_path)

    selected_model_path = MODEL_DIRECTORY / "selected_model.joblib"
    joblib.dump(selected_pipeline, selected_model_path)

    cv_row = cv_results[
        cv_results["model"] == selected_name
    ].iloc[0]

    test_row = test_results[
        test_results["model"] == selected_name
    ].iloc[0]

    selection_info = {
        "selected_model": selected_name,
        "saved_model_file": "selected_model.joblib",
        "selection_method": (
            "Highest mean ROC-AUC from 5-fold stratified "
            "cross-validation on training data"
        ),
        "cross_validation": {
            "accuracy_mean": float(cv_row["accuracy_mean"]),
            "precision_mean": float(cv_row["precision_mean"]),
            "recall_mean": float(cv_row["recall_mean"]),
            "f1_mean": float(cv_row["f1_mean"]),
            "roc_auc_mean": float(cv_row["roc_auc_mean"]),
            "roc_auc_std": float(cv_row["roc_auc_std"]),
        },
        "held_out_test_evaluation": {
            "accuracy": float(test_row["accuracy"]),
            "precision": float(test_row["precision"]),
            "recall_sensitivity": float(
                test_row["recall_sensitivity"]
            ),
            "specificity": float(test_row["specificity"]),
            "f1_score": float(test_row["f1_score"]),
            "roc_auc": float(test_row["roc_auc"]),
            "false_negatives": int(test_row["false_negatives"]),
        },
        "selection_note": (
            "The held-out test results are recorded for reporting "
            "and were not used to rank the models."
        ),
        "usage_limitation": (
            "Educational and research purposes only. "
            "Not intended for clinical diagnosis."
        ),
    }

    info_path = MODEL_DIRECTORY / "selected_model_info.json"

    with open(info_path, "w", encoding="utf-8") as file:
        json.dump(selection_info, file, indent=4)

    print("\nSelected pipeline saved:", selected_model_path)
    print("Selection information saved:", info_path)

    print("\n========== FINAL SELECTION ==========")
    print("Model:", selected_name)
    print("Cross-validation ROC-AUC:", round(
        cv_row["roc_auc_mean"], 4
    ))
    print("Cross-validation F1:", round(
        cv_row["f1_mean"], 4
    ))
    print("Test accuracy:", round(
        test_row["accuracy"], 4
    ))
    print("Test recall:", round(
        test_row["recall_sensitivity"], 4
    ))

    print("\n========== MODEL SELECTION COMPLETED ==========")


if __name__ == "__main__":
    select_and_save_model()