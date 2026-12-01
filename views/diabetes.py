
import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.diabetes_prediction import predict_diabetes


# ---------------- PAGE HEADER ----------------

st.title("🩸 Diabetes Prediction")

st.write(
    """
    Enter the numerical features used by the trained Diabetes
    classification model to explore its prediction output.
    """
)

st.warning(
    """
    **Educational and research use only.**

    This model is not a medical diagnostic tool or clinical
    risk assessment. Its predictions must not guide healthcare decisions.

    The underlying dataset represents women aged 21 and above
    from the Pima population. Its results may not generalize
    to other populations.
    """
)

st.divider()


# ---------------- INPUT FORM ----------------

st.header("Enter Diabetes Dataset Features")

with st.form("diabetes_prediction_form"):

    st.subheader("1. Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        preg = st.number_input(
            "Number of Pregnancies",
            min_value=0,
            max_value=20,
            value=2,
            step=1,
        )

    with col2:
        age = st.number_input(
            "Age (years)",
            min_value=21,
            max_value=120,
            value=30,
            step=1,
        )

    st.divider()

    st.subheader("2. Glucose and Blood Pressure")

    col1, col2 = st.columns(2)

    with col1:
        plas = st.number_input(
            "Plasma Glucose Concentration",
            min_value=1.0,
            max_value=300.0,
            value=None,
            step=1.0,
            help="Optional measurement. Leave empty if unavailable.",
        )

        pres = st.number_input(
            "Diastolic Blood Pressure (mm Hg)",
            min_value=1.0,
            max_value=200.0,
            value=None,
            step=1.0,
            help="Optional measurement. Leave empty if unavailable.",
        )

    with col2:
        skin = st.number_input(
            "Triceps Skin Fold Thickness (mm)",
            min_value=1.0,
            max_value=100.0,
            value=None,
            step=1.0,
            help="Optional measurement. Leave empty if unavailable.",
        )

        mass = st.number_input(
            "Body Mass Index (BMI)",
            min_value=1.0,
            max_value=100.0,
            value=None,
            step=0.1,
            help="Optional measurement. Leave empty if unavailable.",
        )

    st.divider()

    st.subheader("3. Additional Measurements")

    col1, col2 = st.columns(2)

    with col1:
        insu = st.number_input(
            "Serum Insulin (mu U/ml)",
            min_value=1.0,
            max_value=1000.0,
            value=None,
            step=1.0,
            help="Optional measurement. Leave empty if unavailable.",
        )

    with col2:
        pedi = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=5.0,
            value=0.5,
            step=0.01,
        )

    submitted = st.form_submit_button(
        "Generate Prediction",
        type="primary",
        use_container_width=True,
    )


# ---------------- PREDICTION ----------------

if submitted:

    input_data = {
        "preg": preg,
        "plas": plas,
        "pres": pres,
        "skin": skin,
        "insu": insu,
        "mass": mass,
        "pedi": pedi,
        "age": age,
    }

    try:
        with st.spinner("Generating model output..."):
            result = predict_diabetes(input_data)

        st.divider()
        st.header("Prediction Result")

        predicted_class = result["predicted_class"]

        if predicted_class == 1:
            st.error(
                "**Model output: Positive Diabetes class.**"
            )
        else:
            st.success(
                "**Model output: Negative Diabetes class.**"
            )

        st.caption(
            "This classification output does not determine "
            "whether an individual has diabetes."
        )

        st.subheader("Model Probability Distribution")

        probabilities = result["class_probabilities"]

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Negative Class Probability",
                f"{probabilities['negative'] * 100:.2f}%",
            )

        with col2:
            st.metric(
                "Positive Class Probability",
                f"{probabilities['positive'] * 100:.2f}%",
            )

        st.progress(
            probabilities["negative"],
            text="Negative class model probability",
        )

        st.progress(
            probabilities["positive"],
            text="Positive class model probability",
        )

        st.subheader("Model Information")

        st.write("**Selected Model:**", result["model"])

        st.info(result["disclaimer"])

    except (ValueError, FileNotFoundError, RuntimeError) as error:
        st.error(f"Unable to generate prediction: {error}")

    except Exception as error:
        st.error(
            f"An unexpected error occurred: {error}"
        )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Dataset: Pima Indians Diabetes Dataset | "
    "Model: Logistic Regression | Educational use only"
)
