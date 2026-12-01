
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "results" / "metrics"
FIGURES_PATH = PROJECT_ROOT / "results" / "figures"
MODEL_INFO_PATH = PROJECT_ROOT / "models" / "selected_model_info.json"

st.set_page_config(
    page_title="Model Performance | CardioPredict",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Model Performance Evaluation")
st.markdown(
    "Compare the machine learning models using cross-validation "
    "and independent test-set evaluation."
)

st.info(
    "Model selection was based on five-fold stratified cross-validation "
    "on the training data. The held-out test set was used for final evaluation."
)

st.divider()

evaluation_path = METRICS_PATH / "model_evaluation.csv"
cv_path = METRICS_PATH / "cross_validation_results.csv"

if not evaluation_path.exists():
    st.error(f"Evaluation results not found: {evaluation_path}")
    st.stop()

if not cv_path.exists():
    st.error(f"Cross-validation results not found: {cv_path}")
    st.stop()

evaluation_df = pd.read_csv(evaluation_path)
cv_df = pd.read_csv(cv_path)

st.subheader("1. Selected Model")

selected_model = "Logistic Regression"

if MODEL_INFO_PATH.exists():
    import json

    with open(MODEL_INFO_PATH, "r", encoding="utf-8") as file:
        model_info = json.load(file)

    selected_model = model_info.get("model_name", selected_model)

st.success(f"Selected model: **{selected_model}**")

st.caption(
    "The selected model was chosen using mean cross-validation ROC-AUC, "
    "with other metrics considered when assessing overall performance."
)

st.divider()

st.subheader("2. Test Set Evaluation")

st.markdown(
    "The following results show performance on the independent test set."
)

display_columns = [
    column
    for column in [
        "model",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "roc_auc",
    ]
    if column in evaluation_df.columns
]

if display_columns:
    st.dataframe(
        evaluation_df[display_columns].round(4),
        hide_index=True,
        use_container_width=True,
    )
else:
    st.warning("Expected evaluation columns were not found.")

if "model" in evaluation_df.columns:
    st.markdown("### Test Set Metric Comparison")

    metric_options = [
        column
        for column in [
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "roc_auc",
        ]
        if column in evaluation_df.columns
    ]

    if metric_options:
        selected_metric = st.selectbox(
            "Choose a metric",
            metric_options,
        )

        chart_df = evaluation_df.set_index("model")[[selected_metric]]
        st.bar_chart(chart_df)

st.divider()

st.subheader("3. Cross-Validation Results")

st.markdown(
    "Five-fold stratified cross-validation was performed using the "
    "training data to compare model generalization."
)

cv_display_columns = [
    column
    for column in [
        "model",
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
    ]
    if column in cv_df.columns
]

if cv_display_columns:
    st.dataframe(
        cv_df[cv_display_columns].round(4),
        hide_index=True,
        use_container_width=True,
    )
else:
    st.warning(
        "Expected cross-validation columns were not found. "
        "Check cross_validation_results.csv."
    )

if "model" in cv_df.columns:
    cv_metric_options = [
        column
        for column in [
            "accuracy_mean",
            "precision_mean",
            "recall_mean",
            "f1_mean",
            "roc_auc_mean",
        ]
        if column in cv_df.columns
    ]

    if cv_metric_options:
        st.markdown("### Cross-Validation Metric Comparison")

        selected_cv_metric = st.selectbox(
            "Choose a cross-validation metric",
            cv_metric_options,
        )

        st.bar_chart(
            cv_df.set_index("model")[[selected_cv_metric]]
        )

st.divider()

st.subheader("4. ROC Curve Comparison")

roc_path = FIGURES_PATH / "model_roc_comparison.png"

if roc_path.exists():
    st.image(
        str(roc_path),
        caption="ROC curves for the four evaluated models",
        use_container_width=True,
    )
else:
    st.warning("ROC comparison figure was not found.")

st.divider()

st.subheader("5. Confusion Matrices")

confusion_files = sorted(
    FIGURES_PATH.glob("*confusion*.png")
)

if confusion_files:
    for start in range(0, len(confusion_files), 2):
        columns = st.columns(2)

        for column, figure in zip(
            columns,
            confusion_files[start:start + 2],
        ):
            with column:
                st.image(
                    str(figure),
                    caption=figure.stem.replace("_", " ").title(),
                    use_container_width=True,
                )
else:
    st.warning("No confusion matrix figures were found.")

st.divider()

st.subheader("6. Understanding False Negatives")

st.markdown(
    """
    A false negative occurs when the model predicts Class 0 for a record
    whose actual target is Class 1.

    In a healthcare-related classification task, false negatives deserve
    particular attention because the model may fail to identify a positive
    dataset example.

    This project therefore reports recall and confusion matrices alongside
    accuracy. These results do not establish clinical safety or suitability.
    """
)

st.caption(
    "All metrics describe performance on the UCI Cleveland dataset. "
    "They should not be interpreted as evidence of clinical effectiveness."
)
