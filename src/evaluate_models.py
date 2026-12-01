from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

from src.data_split import load_dataset_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIRECTORY = PROJECT_ROOT / "models"
METRICS_DIRECTORY = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIRECTORY = PROJECT_ROOT / "results" / "figures"

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Support Vector Machine": "support_vector_machine.joblib",
    "XGBoost": "xgboost.joblib",
}


def evaluate_models():
    print("\n========== MODEL EVALUATION STARTED ==========")

    METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    FIGURES_DIRECTORY.mkdir(parents=True, exist_ok=True)

    _, X_test, _, y_test = load_dataset_split()

    print("\nTest records:", len(X_test))
    print("Test target distribution:")
    print(y_test.value_counts().sort_index())

    results = []
    roc_curves = []

    for model_name, filename in MODEL_FILES.items():
        model_path = MODEL_DIRECTORY / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}. "
                "Run src.train_models first."
            )

        print("\n" + "=" * 55)
        print(f"Evaluating: {model_name}")
        print("=" * 55)

        pipeline = joblib.load(model_path)

        y_pred = pipeline.predict(X_test)
        y_probability = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )
        roc_auc = roc_auc_score(y_test, y_probability)

        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        specificity = tn / (tn + fp) if (tn + fp) else 0.0

        results.append({
            "model": model_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall_sensitivity": recall,
            "specificity": specificity,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp,
        })

        print(f"Accuracy:     {accuracy:.4f}")
        print(f"Precision:    {precision:.4f}")
        print(f"Recall:       {recall:.4f}")
        print(f"Specificity:  {specificity:.4f}")
        print(f"F1-score:     {f1:.4f}")
        print(f"ROC-AUC:      {roc_auc:.4f}")
        print(f"False negatives: {fn}")

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                y_pred,
                labels=[0, 1],
                target_names=[
                    "No detected disease",
                    "Detected disease",
                ],
                zero_division=0,
            )
        )

        plt.figure(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=[
                "No detected disease",
                "Detected disease",
            ],
            yticklabels=[
                "No detected disease",
                "Detected disease",
            ],
        )

        plt.title(f"{model_name} - Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()

        safe_name = model_name.lower().replace(" ", "_")
        figure_path = (
            FIGURES_DIRECTORY / f"{safe_name}_confusion_matrix.png"
        )

        plt.savefig(figure_path, dpi=300)
        plt.close()

        fpr, tpr, _ = roc_curve(y_test, y_probability)
        roc_curves.append((model_name, fpr, tpr, roc_auc))

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="roc_auc",
        ascending=False,
    )

    metrics_path = METRICS_DIRECTORY / "model_evaluation.csv"
    results_df.to_csv(metrics_path, index=False)

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))
    print(f"\nMetrics saved to: {metrics_path}")

    plt.figure(figsize=(9, 7))

    for model_name, fpr, tpr, auc_value in roc_curves:
        plt.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC = {auc_value:.3f})",
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier",
    )

    plt.title("ROC Curve Comparison - Heart Disease Models")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    roc_path = FIGURES_DIRECTORY / "model_roc_comparison.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()

    print(f"ROC comparison saved to: {roc_path}")
    print("\n========== MODEL EVALUATION COMPLETED ==========")


if __name__ == "__main__":
    evaluate_models()