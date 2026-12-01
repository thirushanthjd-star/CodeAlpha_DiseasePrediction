
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.breast_cancer_prediction import (
    ALL_FEATURES,
    predict_breast_cancer,
)


# ---------------- PAGE HEADER ----------------

st.title("🔬 Breast Cancer Classification")

st.write(
    """
    Explore the Breast Cancer Wisconsin Diagnostic dataset
    using the trained Logistic Regression classification model.
    """
)

st.warning(
    """
    **Educational and research use only.**

    This model is not a medical diagnostic tool and must not
    replace professional medical evaluation.

    The 30 required inputs are numerical measurements extracted
    from fine-needle aspirate (FNA) pathology images. They are
    not ordinary symptoms or measurements that can be estimated
    reliably without the appropriate pathology analysis.
    """
)

st.divider()


# ---------------- DATASET INFORMATION ----------------

st.header("About the Input Measurements")

st.write(
    """
    The model uses 30 numerical features describing the
    characteristics of cell nuclei, including radius, texture,
    perimeter, area, smoothness, compactness, concavity,
    symmetry, and fractal dimension.

    Each characteristic has three measurement groups:
    - Mean
    - Standard error
    - Worst
    """
)

st.info(
    """
    **Recommended:** Upload a CSV containing all 30 required
    measurements. The CSV must use the exact feature names
    expected by the trained model.
    """
)


# ---------------- INPUT METHOD ----------------

input_method = st.radio(
    "Choose an input method",
    [
        "Upload CSV",
        "Manual Entry",
    ],
    horizontal=True,
)

input_data = None


# ---------------- CSV UPLOAD ----------------

if input_method == "Upload CSV":

    st.subheader("Upload Pathology Measurement CSV")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help=(
            "Upload a CSV containing exactly one record "
            "with all 30 model input features."
        ),
    )

    with st.expander("View required feature names"):
        st.code(
            "\n".join(ALL_FEATURES),
            language="text",
        )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            if len(uploaded_df) != 1:
                st.error(
                    "The uploaded CSV must contain exactly "
                    "one prediction record."
                )

            elif set(uploaded_df.columns) != set(ALL_FEATURES):
                missing = sorted(
                    set(ALL_FEATURES) - set(uploaded_df.columns)
                )

                extra = sorted(
                    set(uploaded_df.columns) - set(ALL_FEATURES)
                )

                if missing:
                    st.error(
                        f"Missing columns: {missing}"
                    )

                if extra:
                    st.error(
                        f"Unexpected columns: {extra}"
                    )

            else:
                input_data = uploaded_df.iloc[0].to_dict()

                st.success(
                    "CSV structure validated. "
                    "Ready to generate a prediction."
                )

                with st.expander("Preview uploaded measurements"):
                    st.dataframe(
                        uploaded_df,
                        use_container_width=True,
                    )

        except Exception as error:
            st.error(
                f"Unable to read the uploaded CSV: {error}"
            )


# ---------------- MANUAL INPUT ----------------

else:

    st.subheader("Enter the 30 Numerical Measurements")

    st.info(
        "Use this option only if you already have the "
        "30 pathology-derived measurements."
    )

    with st.form("breast_cancer_prediction_form"):

        manual_values = {}

        groups = [
            ("Mean Measurements", ALL_FEATURES[:10]),
            ("Standard Error Measurements", ALL_FEATURES[10:20]),
            ("Worst Measurements", ALL_FEATURES[20:30]),
        ]

        for group_title, features in groups:

            st.markdown(f"### {group_title}")

            columns = st.columns(2)

            for index, feature in enumerate(features):

                with columns[index % 2]:

                    manual_values[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=0.0,
                        value=0.0,
                        format="%.6f",
                        key=f"bc_{feature}",
                    )

        manual_submitted = st.form_submit_button(
            "Generate Prediction",
            type="primary",
            use_container_width=True,
        )

    if manual_submitted:
        input_data = manual_values


# ---------------- PREDICTION ----------------

if input_data is not None:

    if st.button(
        "Generate Prediction",
        type="primary",
        key="breast_cancer_csv_predict",
        use_container_width=True,
    ):

        try:
            with st.spinner("Generating model output..."):

                result = predict_breast_cancer(input_data)

            st.divider()
            st.header("Prediction Result")

            prediction_label = result["prediction_label"]

            if prediction_label == "Malignant":
                st.error(
                    "**Model output: Malignant class.**"
                )
            else:
                st.success(
                    "**Model output: Benign class.**"
                )

            st.caption(
                "This classification output does not determine "
                "an individual's actual medical condition."
            )

            st.subheader("Model Probability Distribution")

            probabilities = result["probabilities"]

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Benign Class Probability",
                    f"{probabilities['Benign'] * 100:.2f}%",
                )

            with col2:
                st.metric(
                    "Malignant Class Probability",
                    f"{probabilities['Malignant'] * 100:.2f}%",
                )

            st.progress(
                probabilities["Benign"],
                text="Benign class model probability",
            )

            st.progress(
                probabilities["Malignant"],
                text="Malignant class model probability",
            )

            st.subheader("Model Information")

            st.write(
                "**Selected Model:**",
                result["model_name"],
            )

            st.write(
                "**Model File:**",
                result["model_file"],
            )

            st.info(result["disclaimer"])

        except (ValueError, FileNotFoundError, RuntimeError) as error:
            st.error(
                f"Unable to generate prediction: {error}"
            )

        except Exception as error:
            st.error(
                f"An unexpected error occurred: {error}"
            )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Dataset: Breast Cancer Wisconsin (Diagnostic) | "
    "Model: Logistic Regression | Educational use only"
)
