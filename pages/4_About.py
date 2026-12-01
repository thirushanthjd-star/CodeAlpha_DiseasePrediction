
import streamlit as st

st.set_page_config(
    page_title="About | CardioPredict",
    page_icon="ℹ️",
    layout="wide",
)

st.title("ℹ️ About CardioPredict")

st.markdown(
    """
    ### Heart Disease Prediction & Analysis Using Machine Learning

    CardioPredict is a machine learning-based educational project developed
    to explore heart disease classification using the Cleveland Heart Disease
    dataset from the UCI Machine Learning Repository.

    The project demonstrates the complete machine learning workflow,
    including data preprocessing, exploratory data analysis, model training,
    evaluation, model selection, and interactive prediction.
    """
)

st.divider()

st.subheader("🎯 Project Objectives")

st.markdown(
    """
    - Explore and understand heart disease dataset characteristics.
    - Perform data cleaning and preprocessing.
    - Train and compare multiple machine learning algorithms.
    - Evaluate models using appropriate classification metrics.
    - Select a model using stratified cross-validation.
    - Develop an interactive web application for educational predictions.
    """
)

st.divider()

st.subheader("🧠 Machine Learning Algorithms")

models = [
    ("Logistic Regression", "Linear classification algorithm used as the selected model."),
    ("Decision Tree", "Tree-based model that learns decision rules from data."),
    ("Random Forest", "Ensemble model combining multiple decision trees."),
    ("Support Vector Machine", "Model that separates classes using decision boundaries."),
]

for name, description in models:
    with st.expander(name):
        st.write(description)

st.divider()

st.subheader("⚙️ Technology Stack")

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        """
        **Programming and Data Processing**
        - Python
        - Pandas
        - NumPy
        - Scikit-learn
        """
    )

with col2:
    st.markdown(
        """
        **Visualization and Application**
        - Matplotlib
        - Seaborn
        - Streamlit
        - Joblib
        - SQLite
        """
    )

st.divider()

st.subheader("📊 Dataset Information")

st.markdown(
    """
    **Dataset:** Heart Disease Dataset — Cleveland subset

    **Source:** UCI Machine Learning Repository

    **Original records:** 303

    **Input features:** 13

    **Prediction target:** Binary classification

    - Class 0: No heart disease indicated in the dataset.
    - Class 1: Heart disease indicated in the dataset.

    The original target values from 0 to 4 were converted into two classes:
    0 remains Class 0, while values greater than 0 become Class 1.
    """
)

st.link_button(
    "Visit UCI Machine Learning Repository",
    "https://archive.ics.uci.edu/dataset/45/heart+disease",
)

st.divider()

st.subheader("🔬 Methodology")

st.markdown(
    """
    1. Dataset inspection and validation.
    2. Exploratory Data Analysis (EDA).
    3. Missing-value handling and preprocessing.
    4. Stratified training and testing split.
    5. Training four machine learning algorithms.
    6. Five-fold stratified cross-validation.
    7. Model selection using cross-validation ROC-AUC.
    8. Independent test-set evaluation.
    9. Saving the selected preprocessing and prediction pipeline.
    10. Integration into a Streamlit web application.
    """
)

st.divider()

st.subheader("⚠️ Limitations and Responsible Use")

st.warning(
    """
    CardioPredict is an educational and research prototype.

    - It is not a medical diagnostic system.
    - Its predictions must not guide treatment or medical decisions.
    - The dataset is relatively small and represents a historical dataset.
    - Performance on this dataset does not establish performance on other populations.
    - Model probabilities are not validated clinical risk estimates.
    - External clinical validation would be necessary before any real-world medical use.
    """
)

st.divider()

st.subheader("🚀 Future Improvements")

st.markdown(
    """
    - Add model explainability and feature importance.
    - Introduce automated unit and integration testing.
    - Improve input validation and application reliability.
    - Add privacy-conscious local prediction history.
    - Explore external validation using independent datasets.
    - Prepare a comprehensive project report and deployment.
    """
)

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:20px;">
        <h3>❤️ CardioPredict</h3>
        <p>Heart Disease Prediction & Analysis Using Machine Learning</p>
        <p>Educational Machine Learning Project</p>
    </div>
    """,
    unsafe_allow_html=True,
)
