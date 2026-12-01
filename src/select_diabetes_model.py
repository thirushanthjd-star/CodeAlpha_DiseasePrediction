
import json
from pathlib import Path

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent

METRICS_PATH = (
    ROOT_DIR
    / "results"
    / "metrics"
    / "diabetes"
    / "cross_validation_results.csv"
)

MODEL_DIR = ROOT_DIR / "models" / "diabetes"

SELECTED_MODEL_PATH = MODEL_DIR / "selected_model.joblib"
MODEL_INFO_PATH = MODEL_DIR / "selected_model_info.json"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Support Vector Machine": "support_vector_machine.joblib",
}


def main():
    print("\n========== DIABETES MODEL SELECTION STARTED ==========")

    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Cross-validation results not found: {METRICS_PATH}"
        )

    results = pd.read_csv(METRICS_PATH)

    required_columns = {
        "model",
        "roc_auc_mean",
        "roc_auc_std",
        "accuracy_mean",
        "f1_mean",
    }

    missing_columns = required_columns - set(results.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in CV results: {sorted(missing_columns)}"
        )

    results = results.sort_values(
        by=["roc_auc_mean", "f1_mean", "accuracy_mean"],
        ascending=False,
    ).reset_index(drop=True)

    print("\nCross-validation ranking:")
    print(
        results[
            [
                "model",
                "roc_auc_mean",
                "roc_auc_std",
                "accuracy_mean",
                "f1_mean",
            ]
        ].to_string(index=False)
    )

    selected_name = results.iloc[0]["model"]

    if selected_name not in MODEL_FILES:
        raise ValueError(
            f"Unknown model name in CV results: {selected_name}"
        )

    model_filename = MODEL_FILES[selected_name]
    source_model_path = MODEL_DIR / model_filename

    if not source_model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {source_model_path}"
        )

    selected_model = joblib.load(source_model_path)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(selected_model, SELECTED_MODEL_PATH)

    selected_row = results.iloc[0]

    metadata = {
        "disease": "Diabetes",
        "selected_model": selected_name,
        "model_file": SELECTED_MODEL_PATH.name,
        "selection_method": (
            "Highest mean ROC-AUC from 5-fold stratified "
            "cross-validation on training data. "
            "F1-score and accuracy were used as secondary "
            "tie-breakers."
        ),
        "cross_validation": {
            "roc_auc_mean": float(selected_row["roc_auc_mean"]),
            "roc_auc_std": float(selected_row["roc_auc_std"]),
            "accuracy_mean": float(selected_row["accuracy_mean"]),
            "f1_mean": float(selected_row["f1_mean"]),
        },
        "test_set_used_for_selection": False,
        "dataset": "Pima Indians Diabetes Dataset",
        "dataset_records": 768,
        "training_records": 614,
        "testing_records": 154,
        "limitations": [
            "Educational and research use only.",
            "Not a medical diagnostic tool.",
            "The dataset represents women aged 21 and above "
            "from the Pima population.",
            "Performance may not generalize to other populations.",
            "Model probabilities are not calibrated clinical risks.",
        ],
    }

    with open(MODEL_INFO_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nSelected model:", selected_name)
    print("Selection ROC-AUC:", metadata["cross_validation"]["roc_auc_mean"])
    print("Saved model:", SELECTED_MODEL_PATH)
    print("Saved metadata:", MODEL_INFO_PATH)

    print("\n========== DIABETES MODEL SELECTION COMPLETED ==========")


if __name__ == "__main__":
    main()
