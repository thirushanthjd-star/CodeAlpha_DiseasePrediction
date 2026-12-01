
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "heart_disease_cleaned.csv"
FIGURES_PATH = PROJECT_ROOT / "results" / "figures"
METRICS_PATH = PROJECT_ROOT / "results" / "metrics" / "eda_statistical_summary.csv"

st.set_page_config(
    page_title="Data Analysis | CardioPredict",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Heart Disease Data Analysis")
st.markdown(
    "Explore the Cleveland Heart Disease dataset, its characteristics, "
    "distributions, and statistical patterns."
)

st.divider()

if not DATA_PATH.exists():
    st.error(f"Dataset file not found: {DATA_PATH}")
    st.stop()

df = pd.read_csv(DATA_PATH)

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Records", f"{len(df):,}")

with col2:
    st.metric("Input Features", len(df.columns) - 1)

with col3:
    st.metric("Target Classes", df["target"].nunique())

with col4:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

st.markdown("### Dataset Preview")
st.dataframe(df.head(10), use_container_width=True)

st.markdown("### Target Distribution")

target_counts = df["target"].value_counts().sort_index()

target_distribution = pd.DataFrame(
    {
        "Class": ["No heart disease", "Heart disease"],
        "Records": [
            int(target_counts.get(0, 0)),
            int(target_counts.get(1, 0)),
        ],
    }
)

col1, col2 = st.columns(2)

with col1:
    st.dataframe(target_distribution, hide_index=True, use_container_width=True)

with col2:
    st.bar_chart(
        target_distribution.set_index("Class"),
        y="Records",
    )

st.divider()

st.subheader("Exploratory Data Analysis Visualizations")

figure_files = sorted(FIGURES_PATH.glob("*.png")) if FIGURES_PATH.exists() else []

if figure_files:
    figure_names = [file.name for file in figure_files]

    selected_figure = st.selectbox(
        "Select a visualization",
        figure_names,
    )

    selected_path = FIGURES_PATH / selected_figure

    st.image(
        str(selected_path),
        caption=selected_figure.replace("_", " ").replace(".png", "").title(),
        use_container_width=True,
    )

    with st.expander("View all available visualizations"):
        for figure in figure_files:
            st.image(
                str(figure),
                caption=figure.stem.replace("_", " ").title(),
                use_container_width=True,
            )
else:
    st.warning("No EDA visualization files were found in results/figures.")

st.divider()

st.subheader("Statistical Summary")

if METRICS_PATH.exists():
    summary = pd.read_csv(METRICS_PATH)
    st.dataframe(summary, use_container_width=True)
else:
    st.info("The EDA statistical summary file is not available.")

st.caption(
    "Dataset: UCI Machine Learning Repository — Heart Disease Dataset. "
    "This analysis is for educational and research purposes only."
)
