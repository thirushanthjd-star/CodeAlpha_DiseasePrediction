from pathlib import Path
import json
import shutil

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_FILE = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "breast_cancer"
    / "cross_validation_results.csv"
)

MODEL_DIRECTORY = (
    PROJECT_ROOT
    / "models"
    / "breast_cancer"
)

SELECTED_MODEL_FILE = (
    MODEL_DIRECTORY
    / "selected_model.joblib"
)

METADATA_FILE = (
    MODEL_DIRECTORY
    / "selected_model_info.json"
)


MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Support Vector Machine": "support_vector_machine.joblib",
}


def select_breast_cancer_model():

    print("\n========== BREAST CANCER MODEL SELECTION ==========")

    results_df = pd.read_csv(RESULTS_FILE)

    if results_df.empty:
        raise ValueError("Cross-validation results are empty.")

    results_df = results_df.sort_values(
        by="roc_auc_mean",
        ascending=False,
    )

    print("\nCross-validation ranking:")
    print(
        results_df[
            [
                "model",
                "accuracy_mean",
                "f1_mean",
                "roc_auc_mean",
            ]
        ].to_string(index=False)
    )

    best_model_name = results_df.iloc[0]["model"]

    if best_model_name not in MODEL_FILES:
        raise ValueError(
            f"Unknown model: {best_model_name}"
        )

    source_model = (
        MODEL_DIRECTORY
        / MODEL_FILES[best_model_name]
    )

    if not source_model.exists():
        raise FileNotFoundError(
            f"Model file not found: {source_model}"
        )

    shutil.copy2(
        source_model,
        SELECTED_MODEL_FILE,
    )

    best_metrics = results_df.iloc[0].to_dict()

    metadata = {
        "disease": "Breast Cancer",
        "dataset": "Breast Cancer Wisconsin (Diagnostic)",
        "selected_model": best_model_name,
        "selection_metric": "Mean ROC-AUC",
        "selection_method": "Stratified 5-Fold Cross-Validation",
        "training_records": 455,
        "testing_records": 114,
        "input_features": 30,
        "target_encoding": {
            "0": "Benign",
            "1": "Malignant",
        },
        "test_set_used_for_selection": False,
        "cross_validation_metrics": best_metrics,
        "model_file": "selected_model.joblib",
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("\nSelected model:", best_model_name)
    print("Selection metric: Mean ROC-AUC")
    print("Mean ROC-AUC:", round(best_metrics["roc_auc_mean"], 4))

    print("\nSelected model saved:")
    print(SELECTED_MODEL_FILE)

    print("\nMetadata saved:")
    print(METADATA_FILE)

    print("\n========== MODEL SELECTION COMPLETED ==========")


if __name__ == "__main__":
    select_breast_cancer_model()