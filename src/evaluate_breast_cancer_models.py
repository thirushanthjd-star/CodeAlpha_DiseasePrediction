from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "breast_cancer"
    / "breast_cancer_test.csv"
)

MODEL_DIRECTORY = (
    PROJECT_ROOT
    / "models"
    / "breast_cancer"
)

RESULTS_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "breast_cancer"
)

FIGURES_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "breast_cancer"
)

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Support Vector Machine": "support_vector_machine.joblib",
}


def evaluate_breast_cancer_models():

    print("\n========== BREAST CANCER MODEL EVALUATION ==========")

    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    test_df = pd.read_csv(TEST_FILE)

    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    print("\nTesting records:", len(X_test))
    print("Input features:", X_test.shape[1])

    results = []
    roc_curves = []

    for model_name, model_filename in MODEL_FILES.items():

        print(f"\nEvaluating {model_name}...")

        model_path = MODEL_DIRECTORY / model_filename

        model = joblib.load(model_path)

        y_pred = model.predict(X_test)

        y_probability = model.predict_proba(X_test)[:, 1]

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1],
        ).ravel()

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            zero_division=0,
        )

        recall = recall_score(
            y_test,
            y_pred,
            zero_division=0,
        )

        specificity = tn / (tn + fp) if (tn + fp) else 0

        f1 = f1_score(
            y_test,
            y_pred,
            zero_division=0,
        )

        roc_auc = roc_auc_score(
            y_test,
            y_probability,
        )

        results.append({
            "model": model_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall_sensitivity": recall,
            "specificity": specificity,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        })

        print("Accuracy:", round(accuracy, 4))
        print("Precision:", round(precision, 4))
        print("Sensitivity:", round(recall, 4))
        print("Specificity:", round(specificity, 4))
        print("F1-score:", round(f1, 4))
        print("ROC-AUC:", round(roc_auc, 4))

        print(
            f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}"
        )

        display = ConfusionMatrixDisplay.from_predictions(
            y_test,
            y_pred,
            labels=[0, 1],
            display_labels=["Benign", "Malignant"],
            cmap="Blues",
            values_format="d",
        )

        display.ax_.set_title(
            f"{model_name} - Confusion Matrix"
        )

        plt.tight_layout()

        safe_name = model_filename.replace(".joblib", "")

        plt.savefig(
            FIGURES_DIRECTORY
            / f"{safe_name}_confusion_matrix.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        roc_curves.append(
            (model_name, y_probability)
        )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIRECTORY / "model_evaluation.csv",
        index=False,
    )

    print("\n========== FINAL TEST SET COMPARISON ==========")

    print(
        results_df[
            [
                "model",
                "accuracy",
                "precision",
                "recall_sensitivity",
                "specificity",
                "f1_score",
                "roc_auc",
            ]
        ].to_string(index=False)
    )

    plt.figure(figsize=(9, 7))

    for model_name, probabilities in roc_curves:

        RocCurveDisplay.from_predictions(
            y_test,
            probabilities,
            name=model_name,
            ax=plt.gca(),
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier",
    )

    plt.title("Breast Cancer Model ROC Curve Comparison")
    plt.tight_layout()
    plt.legend()

    plt.savefig(
        FIGURES_DIRECTORY / "model_roc_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print("\nEvaluation results saved:")
    print(RESULTS_DIRECTORY / "model_evaluation.csv")

    print("\nFigures saved:")
    print(FIGURES_DIRECTORY)

    print("\n========== MODEL EVALUATION COMPLETED ==========")


if __name__ == "__main__":
    evaluate_breast_cancer_models()