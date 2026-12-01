
import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import predict_heart_disease


# ---------------- PAGE HEADER ----------------

st.title("❤️ Heart Disease Prediction")

st.write(
    """
    Enter the required features from the Cleveland Heart Disease
    dataset to explore the classification output of the trained model.
    """
)

st.warning(
    """
    **Educational use only.**

    This model is not a medical diagnostic tool or clinical
    risk assessment. Do not use its output for healthcare decisions.
    """
)

st.divider()


# ---------------- INPUT FORM ----------------

st.header("Enter Heart Disease Features")

with st.form("heart_disease_form"):

    st.subheader("1. Basic Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=50,
            step=1,
        )

    with col2:
        sex_label = st.selectbox(
            "Sex (dataset category)",
            ["Male", "Female"],
        )

    st.divider()

    st.subheader("2. Heart and Blood Measurements")

    col1, col2 = st.columns(2)

    with col1:
        trestbps = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=1,
            max_value=300,
            value=130,
        )

        chol = st.number_input(
            "Serum Cholesterol (mg/dl)",
            min_value=1,
            max_value=1000,
            value=240,
        )

        thalach = st.number_input(
            "Maximum Heart Rate Achieved",
            min_value=1,
            max_value=300,
            value=150,
        )

    with col2:
        oldpeak = st.number_input(
            "ST Depression (oldpeak)",
            min_value=0.0,
            max_value=20.0,
            value=1.0,
            step=0.1,
        )

        fbs_label = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dl",
            ["No", "Yes"],
        )

        exang_label = st.selectbox(
            "Exercise-Induced Angina",
            ["No", "Yes"],
        )

    st.divider()

    st.subheader("3. Additional Clinical Dataset Features")

    col1, col2 = st.columns(2)

    with col1:
        cp_label = st.selectbox(
            "Chest Pain Type",
            [
                "Typical angina",
                "Atypical angina",
                "Non-anginal pain",
                "Asymptomatic",
            ],
        )

        restecg_label = st.selectbox(
            "Resting ECG Result",
            [
                "Normal",
                "ST-T wave abnormality",
                "Left ventricular hypertrophy",
            ],
        )

        slope_label = st.selectbox(
            "Slope of Peak Exercise ST Segment",
            [
                "Upsloping",
                "Flat",
                "Downsloping",
            ],
        )

    with col2:
        ca = st.selectbox(
            "Number of Major Vessels (0–3)",
            [0, 1, 2, 3],
        )

        thal_label = st.selectbox(
            "Thalassemia Category",
            [
                "Normal",
                "Fixed defect",
                "Reversible defect",
            ],
        )

    submitted = st.form_submit_button(
        "Generate Prediction",
        type="primary",
        use_container_width=True,
    )


# ---------------- PREDICTION ----------------

if submitted:

    input_data = {
        "age": age,
        "sex": 1 if sex_label == "Male" else 0,
        "cp": {
            "Typical angina": 1,
            "Atypical angina": 2,
            "Non-anginal pain": 3,
            "Asymptomatic": 4,
        }[cp_label],
        "trestbps": trestbps,
        "chol": chol,
        "fbs": 1 if fbs_label == "Yes" else 0,
        "restecg": {
            "Normal": 0,
            "ST-T wave abnormality": 1,
            "Left ventricular hypertrophy": 2,
        }[restecg_label],
        "thalach": thalach,
        "exang": 1 if exang_label == "Yes" else 0,
        "oldpeak": oldpeak,
        "slope": {
            "Upsloping": 1,
            "Flat": 2,
            "Downsloping": 3,
        }[slope_label],
        "ca": ca,
        "thal": {
            "Normal": 3,
            "Fixed defect": 6,
            "Reversible defect": 7,
        }[thal_label],
    }

    try:
        with st.spinner("Generating model output..."):
            result = predict_heart_disease(input_data)

        st.divider()
        st.header("Prediction Result")

        predicted_class = result["predicted_class"]

        if predicted_class == 1:
            st.error(
                "**Model output: Class 1 — Heart disease dataset class.**"
            )
        else:
            st.success(
                "**Model output: Class 0 — No heart disease dataset class.**"
            )

        st.caption(
            "This is a classification result, not a determination "
            "of an individual's actual health status."
        )

        st.subheader("Model Probability Distribution")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Class 0 Model Probability",
                f"{result['class_0_probability'] * 100:.2f}%",
            )

        with col2:
            st.metric(
                "Class 1 Model Probability",
                f"{result['class_1_probability'] * 100:.2f}%",
            )

        st.progress(
            float(result["class_0_probability"]),
            text="Class 0 model probability",
        )

        st.progress(
            float(result["class_1_probability"]),
            text="Class 1 model probability",
        )

        st.subheader("Model Information")

        info_col1, info_col2, info_col3 = st.columns(3)

        with info_col1:
            st.write("**Model**")
            st.write(result["model_name"])

        with info_col2:
            st.write("**Decision Threshold**")
            st.write(result["decision_threshold"])

        with info_col3:
            st.write("**Model File**")
            st.write(result["model_file"])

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
    "Dataset: UCI Cleveland Heart Disease Dataset | "
    "Model: Logistic Regression | Educational use only"
)
