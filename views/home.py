
import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import predict_heart_disease
from src.diabetes_prediction import predict_diabetes
from src.breast_cancer_prediction import (
    ALL_FEATURES,
    predict_breast_cancer,
)


# ============================================================
# SESSION STATE
# ============================================================

if "selected_disease" not in st.session_state:
    st.session_state.selected_disease = "heart"


# ============================================================
# GLOBAL STYLING
# ============================================================

st.markdown(
    """
    <style>

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background-color: #DCEAFF !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    .block-container {
        background: transparent !important;
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }

    h1, h2, h3 {
        color: #29466F !important;
        letter-spacing: -0.4px;
    }

    h1, h2 {
        font-weight: 800 !important;
    }

    p {
        color: #526A89;
    }

    .hero {
        background: transparent;
        padding: 8px 0 22px 0;
        margin-bottom: 12px;
    }

    .hero-title {
        font-size: 36px;
        font-weight: 800;
        color: #29466F;
        margin: 0;
        letter-spacing: -1px;
    }

    .disease-card {
        border: 1px solid transparent;
        border-radius: 17px;
        padding: 23px 20px;
        min-height: 185px;
        margin-bottom: 12px;
        box-shadow: 0 4px 14px rgba(55, 96, 150, 0.08);
        transition: all 0.22s ease;
    }

    .disease-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 20px rgba(55, 96, 150, 0.14);
    }

    .disease-icon {
        font-size: 35px;
        margin-bottom: 13px;
    }

    .disease-card-title {
        font-size: 20px;
        font-weight: 750;
        margin-bottom: 8px;
    }

    .disease-card-description {
        font-size: 13px;
        line-height: 1.6;
    }

    .heart-card {
        background: #FCE8EC;
        border-color: #F3CDD6;
    }

    .heart-card .disease-card-title {
        color: #89505D;
    }

    .heart-card .disease-card-description {
        color: #916B74;
    }

    .heart-card.selected-card {
        background: #FCE8EC;
        border: 1px solid #F3CDD6;
    }

    .diabetes-card {
        background: #E1F3E9;
        border-color: #C5E6D2;
    }

    .diabetes-card .disease-card-title {
        color: #426D55;
    }

    .diabetes-card .disease-card-description {
        color: #648572;
    }

    .diabetes-card.selected-card {
        background: #E1F3E9;
        border: 1px solid #C5E6D2;
    }

    .cancer-card {
        background: #F0E9FC;
        border-color: #DDD0F4;
    }

    .cancer-card .disease-card-title {
        color: #69538A;
    }

    .cancer-card .disease-card-description {
        color: #81719C;
    }

    .cancer-card.selected-card {
        background: #F0E9FC;
        border: 1px solid #DDD0F4;
    }

    div.stButton > button {
        border-radius: 11px;
        font-weight: 700;
        min-height: 44px;
        transition: all 0.2s ease;
        box-shadow: 0 3px 8px rgba(67, 112, 166, 0.07);
    }

    div.stButton:has(button[kind="primary"]) > button {
        border-radius: 11px;
    }

    div[data-testid="stHorizontalBlock"] > div:nth-child(1)
    div.stButton > button {
        background: #E9AEBB !important;
        color: #70414D !important;
        border: 1px solid #E9AEBB !important;
    }

    div[data-testid="stHorizontalBlock"] > div:nth-child(1)
    div.stButton > button:hover {
        background: #DF9CAB !important;
        border-color: #DF9CAB !important;
    }

    div[data-testid="stHorizontalBlock"] > div:nth-child(2)
    div.stButton > button {
        background: #9BCDB0 !important;
        color: #355E46 !important;
        border: 1px solid #9BCDB0 !important;
    }

    div[data-testid="stHorizontalBlock"] > div:nth-child(2)
    div.stButton > button:hover {
        background: #87BFA0 !important;
        border-color: #87BFA0 !important;
    }

    div[data-testid="stHorizontalBlock"] > div:nth-child(3)
    div.stButton > button {
        background: #B9A5DF !important;
        color: #554477 !important;
        border: 1px solid #B9A5DF !important;
    }

    div[data-testid="stHorizontalBlock"] > div:nth-child(3)
    div.stButton > button:hover {
        background: #A991D5 !important;
        border-color: #A991D5 !important;
    }

    div.stFormSubmitButton > button {
        background: #6F9EDB !important;
        color: #FFFFFF !important;
        border: 1px solid #6F9EDB !important;
        border-radius: 11px;
        font-weight: 700;
        min-height: 47px;
    }

    div.stFormSubmitButton > button:hover {
        background: #5688CC !important;
        color: #FFFFFF !important;
        border-color: #5688CC !important;
    }

    div[data-testid="stForm"] {
        background: #F8FBFF;
        border: 1px solid #B9D2F2;
        border-radius: 17px;
        padding: 24px;
        box-shadow: 0 4px 14px rgba(67, 112, 166, 0.07);
    }

    div[data-testid="stNumberInput"] label,
    div[data-testid="stSelectbox"] label {
        font-weight: 600;
        color: #3D587A;
    }

    div[data-testid="stNumberInput"] input {
        background: #F8FBFF;
        border-radius: 8px;
    }

    div[data-testid="stNumberInput"] input:focus {
        border-color: #83AFE3;
        box-shadow: 0 0 0 1px #83AFE3;
    }

    div[data-testid="stSelectbox"] > div > div {
        border-radius: 8px;
    }

    .result-card {
        border-radius: 15px;
        padding: 23px;
        margin: 12px 0 20px 0;
        border: 1px solid transparent;
    }

    .result-positive {
        background: #FFF1F2;
        border-color: #F4CDD2;
    }

    .result-negative {
        background: #ECF8F1;
        border-color: #C9E8D4;
    }

    .result-heading {
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1px;
        color: #64748B;
        text-transform: uppercase;
    }

    .result-value {
        font-size: 25px;
        font-weight: 800;
        margin-top: 8px;
        color: #29466F;
    }

    div[data-testid="stMetric"] {
        background: #F8FBFF;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #C5D9F2;
        box-shadow: 0 2px 7px rgba(67, 112, 166, 0.05);
    }

    div[data-testid="stMetricLabel"] {
        color: #627B9B;
    }

    div[data-testid="stProgressBar"] > div {
        background: #D5E4F7;
        border-radius: 20px;
    }

    div[data-testid="stProgressBar"] > div > div {
        background: #6F9EDB;
        border-radius: 20px;
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        margin-top: 25px;
        margin-bottom: 25px;
        opacity: 0.5;
        border-color: #B9D2F2;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# RESULT DISPLAY FUNCTIONS
# ============================================================

def show_result_card(title, positive):

    result_class = (
        "result-positive"
        if positive
        else "result-negative"
    )

    st.markdown(
        f"""
        <div class="result-card {result_class}">
            <div class="result-heading">
                Classification Result
            </div>
            <div class="result-value">
                {title}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_probability(
    label_1,
    probability_1,
    label_2,
    probability_2,
):

    st.subheader("📊 Prediction Probability")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            label_1,
            f"{probability_1 * 100:.2f}%",
        )

        st.progress(
            float(probability_1),
            text=label_1,
        )

    with col2:

        st.metric(
            label_2,
            f"{probability_2 * 100:.2f}%",
        )

        st.progress(
            float(probability_2),
            text=label_2,
        )


# ============================================================
# HERO SECTION
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">
            Disease Prediction
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DISEASE SELECTION
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    selected_class = (
        "selected-card"
        if st.session_state.selected_disease == "heart"
        else ""
    )

    st.markdown(
        f"""
        <div class="disease-card heart-card {selected_class}">
            <div class="disease-icon">❤️</div>
            <div class="disease-card-title">Heart Disease</div>
            <div class="disease-card-description">
                Explore heart disease classification using
                13 structured dataset features.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        "Explore Heart Disease →",
        key="heart_navigation",
        use_container_width=True,
    ):

        st.session_state.selected_disease = "heart"
        st.rerun()


with col2:

    selected_class = (
        "selected-card"
        if st.session_state.selected_disease == "diabetes"
        else ""
    )

    st.markdown(
        f"""
        <div class="disease-card diabetes-card {selected_class}">
            <div class="disease-icon">🩸</div>
            <div class="disease-card-title">Diabetes</div>
            <div class="disease-card-description">
                Explore diabetes classification using
                glucose, blood pressure, and other dataset features.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        "Explore Diabetes →",
        key="diabetes_navigation",
        use_container_width=True,
    ):

        st.session_state.selected_disease = "diabetes"
        st.rerun()


with col3:

    selected_class = (
        "selected-card"
        if st.session_state.selected_disease == "breast_cancer"
        else ""
    )

    st.markdown(
        f"""
        <div class="disease-card cancer-card {selected_class}">
            <div class="disease-icon">🔬</div>
            <div class="disease-card-title">Breast Cancer</div>
            <div class="disease-card-description">
                Explore cell-nucleus classification using
                30 numerical pathology dataset features.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        "Explore Breast Cancer →",
        key="breast_cancer_navigation",
        use_container_width=True,
    ):

        st.session_state.selected_disease = "breast_cancer"
        st.rerun()


st.divider()


# ============================================================
# HEART DISEASE
# ============================================================

if st.session_state.selected_disease == "heart":

    st.header("❤️ Heart Disease Prediction")

    st.write(
        "Enter the required heart disease dataset features."
    )

    with st.form("heart_disease_form"):

        st.subheader("👤 Basic Information")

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

        st.subheader("💓 Heart and Blood Measurements")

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

        st.subheader("🩺 Additional Dataset Features")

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

        heart_submitted = st.form_submit_button(
            "🚀 Generate Prediction",
            type="primary",
            use_container_width=True,
        )

    if heart_submitted:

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

            with st.spinner("Analyzing input features..."):

                result = predict_heart_disease(input_data)

            st.divider()
            st.header("📋 Prediction Results")

            if result["predicted_class"] == 1:

                show_result_card(
                    "Heart Disease",
                    True,
                )

            else:

                show_result_card(
                    "No Heart Disease",
                    False,
                )

            st.caption(
                "This is a classification result, not a medical diagnosis."
            )

            show_probability(
                "Probability of No Heart Disease",
                result["class_0_probability"],
                "Probability of Heart Disease",
                result["class_1_probability"],
            )

            st.subheader("⚙️ Prediction Information")

            col1, col2 = st.columns(2)

            with col1:

                st.write("**Algorithm**")
                st.write(result["model_name"])

            with col2:

                st.write("**Decision Threshold**")
                st.write(result["decision_threshold"])

        except (ValueError, FileNotFoundError, RuntimeError) as error:

            st.error(f"Unable to generate prediction: {error}")

        except Exception as error:

            st.error(f"An unexpected error occurred: {error}")


# ============================================================
# DIABETES
# ============================================================

elif st.session_state.selected_disease == "diabetes":

    st.header("🩸 Diabetes Prediction")

    st.write(
        "Enter the required diabetes dataset features."
    )

    with st.form("diabetes_prediction_form"):

        st.subheader("👤 Personal Information")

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

        st.subheader("🧪 Glucose and Blood Pressure")

        col1, col2 = st.columns(2)

        with col1:

            plas = st.number_input(
                "Plasma Glucose Concentration",
                min_value=1.0,
                max_value=300.0,
                value=None,
                step=1.0,
                help="Optional. Leave empty if unavailable.",
            )

            pres = st.number_input(
                "Diastolic Blood Pressure (mm Hg)",
                min_value=1.0,
                max_value=200.0,
                value=None,
                step=1.0,
                help="Optional. Leave empty if unavailable.",
            )

        with col2:

            skin = st.number_input(
                "Triceps Skin Fold Thickness (mm)",
                min_value=1.0,
                max_value=100.0,
                value=None,
                step=1.0,
                help="Optional. Leave empty if unavailable.",
            )

            mass = st.number_input(
                "Body Mass Index (BMI)",
                min_value=1.0,
                max_value=100.0,
                value=None,
                step=0.1,
                help="Optional. Leave empty if unavailable.",
            )

        st.divider()

        st.subheader("📈 Additional Measurements")

        col1, col2 = st.columns(2)

        with col1:

            insu = st.number_input(
                "Serum Insulin (mu U/ml)",
                min_value=1.0,
                max_value=1000.0,
                value=None,
                step=1.0,
                help="Optional. Leave empty if unavailable.",
            )

        with col2:

            pedi = st.number_input(
                "Diabetes Pedigree Function",
                min_value=0.0,
                max_value=5.0,
                value=0.5,
                step=0.01,
            )

        diabetes_submitted = st.form_submit_button(
            "🚀 Generate Prediction",
            type="primary",
            use_container_width=True,
        )

    if diabetes_submitted:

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

            with st.spinner("Analyzing input features..."):

                result = predict_diabetes(input_data)

            st.divider()
            st.header("📋 Prediction Results")

            if result["predicted_class"] == 1:

                show_result_card(
                    "Diabetes",
                    True,
                )

            else:

                show_result_card(
                    "No Diabetes",
                    False,
                )

            st.caption(
                "This is a classification result, not a medical diagnosis."
            )

            probabilities = result["class_probabilities"]

            show_probability(
                "Probability of No Diabetes",
                probabilities["negative"],
                "Probability of Diabetes",
                probabilities["positive"],
            )

            st.subheader("⚙️ Prediction Information")

            st.write(
                "**Algorithm:**",
                result["model"],
            )

        except (ValueError, FileNotFoundError, RuntimeError) as error:

            st.error(f"Unable to generate prediction: {error}")

        except Exception as error:

            st.error(f"An unexpected error occurred: {error}")


# ============================================================
# BREAST CANCER
# ============================================================

elif st.session_state.selected_disease == "breast_cancer":

    st.header("🔬 Breast Cancer Classification")

    st.write("Enter the 30 numerical dataset features.")

    with st.form("breast_cancer_prediction_form"):

        manual_values = {}

        groups = [
            ("1. Mean Measurements", ALL_FEATURES[:10]),
            ("2. Standard Error Measurements", ALL_FEATURES[10:20]),
            ("3. Worst Measurements", ALL_FEATURES[20:30]),
        ]

        for group_title, features in groups:

            st.subheader(group_title)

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

            st.divider()

        breast_cancer_submitted = st.form_submit_button(
            "🚀 Generate Prediction",
            type="primary",
            use_container_width=True,
        )

    if breast_cancer_submitted:

        try:

            with st.spinner("Analyzing pathology dataset features..."):

                result = predict_breast_cancer(manual_values)

            st.divider()
            st.header("📋 Prediction Results")

            prediction_label = result["prediction_label"]

            if prediction_label == "Malignant":

                show_result_card(
                    "Breast Cancer",
                    True,
                )

            else:

                show_result_card(
                    "No Breast Cancer",
                    False,
                )

            st.caption(
                "This is a classification result, not a medical diagnosis."
            )

            probabilities = result["probabilities"]

            show_probability(
                "Probability of No Breast Cancer",
                probabilities["Benign"],
                "Probability of Breast Cancer",
                probabilities["Malignant"],
            )

            st.subheader("⚙️ Prediction Information")

            st.write(
                "**Algorithm:**",
                result["model_name"],
            )

        except (ValueError, FileNotFoundError, RuntimeError) as error:

            st.error(
                f"Unable to generate prediction: {error}"
            )

        except Exception as error:

            st.error(
                f"An unexpected error occurred: {error}"
            )
