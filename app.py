
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
VIEWS_DIR = PROJECT_ROOT / "views"


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------- GLOBAL STYLING ----------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- PAGE REGISTRATION ----------------

home_page = st.Page(
    str(VIEWS_DIR / "home.py"),
    title="Home",
    icon="🏠",
    default=True,
)

diabetes_page = st.Page(
    str(VIEWS_DIR / "diabetes.py"),
    title="Diabetes",
    icon="🩸",
)

breast_cancer_page = st.Page(
    str(VIEWS_DIR / "breast_cancer.py"),
    title="Breast Cancer",
    icon="🔬",
)


# ---------------- HIDDEN NAVIGATION ----------------

navigation = st.navigation(
    [
        home_page,
        diabetes_page,
        breast_cancer_page,
    ],
    position="hidden",
)


# ---------------- RUN APPLICATION ----------------

navigation.run()
