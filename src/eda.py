
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "uci_heart_disease_source"
    / "processed.cleveland.data"
)

FIGURE_DIRECTORY = PROJECT_ROOT / "results" / "figures"
METRICS_DIRECTORY = PROJECT_ROOT / "results" / "metrics"

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num",
]

sns.set_theme(style="whitegrid", palette="Set2")


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(
        DATASET_PATH,
        header=None,
        names=COLUMNS,
        na_values=["?"],
        skipinitialspace=True,
    )

    # Convert original five-level target into binary target.
    df["target"] = (df["num"] > 0).astype(int)

    return df


# ============================================================
# 3. CREATE OUTPUT DIRECTORIES
# ============================================================

def create_output_directories():
    FIGURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    METRICS_DIRECTORY.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. SAVE FIGURES
# ============================================================

def save_figure(filename):
    output_path = FIGURE_DIRECTORY / filename

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved figure: {output_path}")


# ============================================================
# 5. TARGET DISTRIBUTION
# ============================================================

def plot_target_distribution(df):
    plt.figure(figsize=(8, 5))

    ax = sns.countplot(
        data=df,
        x="target",
        hue="target",
        legend=False,
    )

    ax.set_title("Heart Disease Target Distribution")
    ax.set_xlabel("Target (0 = No Disease, 1 = Disease)")
    ax.set_ylabel("Number of Records")

    for container in ax.containers:
        ax.bar_label(container)

    save_figure("01_target_distribution.png")


# ============================================================
# 6. AGE DISTRIBUTION
# ============================================================

def plot_age_distribution(df):
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="age",
        bins=20,
        kde=True,
    )

    plt.title("Age Distribution")
    plt.xlabel("Age (Years)")
    plt.ylabel("Frequency")

    save_figure("02_age_distribution.png")


# ============================================================
# 7. GENDER DISTRIBUTION
# ============================================================

def plot_gender_distribution(df):
    gender_labels = {
        0: "Female",
        1: "Male",
    }

    gender_df = df.copy()
    gender_df["gender"] = gender_df["sex"].map(gender_labels)

    plt.figure(figsize=(7, 5))

    ax = sns.countplot(
        data=gender_df,
        x="gender",
        hue="gender",
        order=["Female", "Male"],
        legend=False,
    )

    ax.set_title("Gender Distribution")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Number of Records")

    for container in ax.containers:
        ax.bar_label(container)

    save_figure("03_gender_distribution.png")


# ============================================================
# 8. CHEST PAIN DISTRIBUTION
# ============================================================

def plot_chest_pain_distribution(df):
    plt.figure(figsize=(8, 5))

    ax = sns.countplot(
        data=df,
        x="cp",
        hue="cp",
        order=[1, 2, 3, 4],
        legend=False,
    )

    ax.set_title("Chest Pain Type Distribution")
    ax.set_xlabel("Chest Pain Category Code")
    ax.set_ylabel("Number of Records")

    for container in ax.containers:
        ax.bar_label(container)

    save_figure("04_chest_pain_distribution.png")


# ============================================================
# 9. CHOLESTEROL DISTRIBUTION
# ============================================================

def plot_cholesterol_distribution(df):
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="chol",
        bins=25,
        kde=True,
    )

    plt.title("Serum Cholesterol Distribution")
    plt.xlabel("Cholesterol (mg/dl)")
    plt.ylabel("Frequency")

    save_figure("05_cholesterol_distribution.png")


# ============================================================
# 10. CHOLESTEROL OUTLIER VISUALIZATION
# ============================================================

def plot_cholesterol_boxplot(df):
    plt.figure(figsize=(8, 4))

    sns.boxplot(
        data=df,
        x="chol",
    )

    plt.title("Cholesterol Boxplot")
    plt.xlabel("Cholesterol (mg/dl)")

    save_figure("06_cholesterol_boxplot.png")


# ============================================================
# 11. RESTING BLOOD PRESSURE
# ============================================================

def plot_blood_pressure_distribution(df):
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="trestbps",
        bins=20,
        kde=True,
    )

    plt.title("Resting Blood Pressure Distribution")
    plt.xlabel("Resting Blood Pressure (mm Hg)")
    plt.ylabel("Frequency")

    save_figure("07_blood_pressure_distribution.png")


# ============================================================
# 12. MAXIMUM HEART RATE
# ============================================================

def plot_max_heart_rate_distribution(df):
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="thalach",
        bins=20,
        kde=True,
    )

    plt.title("Maximum Heart Rate Distribution")
    plt.xlabel("Maximum Heart Rate")
    plt.ylabel("Frequency")

    save_figure("08_max_heart_rate_distribution.png")


# ============================================================
# 13. OLDPEAK DISTRIBUTION
# ============================================================

def plot_oldpeak_distribution(df):
    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="oldpeak",
        bins=20,
        kde=True,
    )

    plt.title("Oldpeak Distribution")
    plt.xlabel("Oldpeak (ST Depression)")
    plt.ylabel("Frequency")

    save_figure("09_oldpeak_distribution.png")


# ============================================================
# 14. NUMERICAL CORRELATION HEATMAP
# ============================================================

def plot_correlation_heatmap(df):
    numerical_columns = [
        "age",
        "trestbps",
        "chol",
        "thalach",
        "oldpeak",
        "target",
    ]

    correlation = df[numerical_columns].corr()

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )

    plt.title("Numerical Feature Correlation Heatmap")

    save_figure("10_correlation_heatmap.png")


# ============================================================
# 15. FEATURE COMPARISON BY TARGET
# ============================================================

def plot_feature_comparisons(df):
    features = [
        ("age", "Age by Heart Disease Target"),
        ("chol", "Cholesterol by Heart Disease Target"),
        ("thalach", "Maximum Heart Rate by Heart Disease Target"),
        ("oldpeak", "Oldpeak by Heart Disease Target"),
        ("trestbps", "Resting Blood Pressure by Heart Disease Target"),
    ]

    for index, (feature, title) in enumerate(features, start=11):
        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x="target",
            y=feature,
            hue="target",
            legend=False,
        )

        plt.title(title)
        plt.xlabel("Target (0 = No Disease, 1 = Disease)")
        plt.ylabel(feature)

        save_figure(f"{index:02d}_{feature}_by_target.png")


# ============================================================
# 16. GENERATE NUMERICAL SUMMARY
# ============================================================

def save_statistical_summary(df):
    summary = df.describe().T

    output_path = METRICS_DIRECTORY / "eda_statistical_summary.csv"

    summary.to_csv(output_path)

    print(f"Saved statistical summary: {output_path}")


# ============================================================
# 17. PRINT EDA REPORT
# ============================================================

def print_eda_report(df):
    print("\n========== EXPLORATORY DATA ANALYSIS ==========")

    print("\nDataset shape:")
    print(df.shape)

    print("\nTarget distribution:")
    print(df["target"].value_counts().sort_index())

    print("\nMissing values:")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    print("\nNumerical feature summary:")
    print(
        df[
            ["age", "trestbps", "chol", "thalach", "oldpeak"]
        ].describe()
    )

    print("\nOriginal target distribution:")
    print(df["num"].value_counts().sort_index())

    print("\nEDA report completed.")


# ============================================================
# 18. MAIN EXECUTION
# ============================================================

def main():
    print("Starting Exploratory Data Analysis...")

    create_output_directories()

    df = load_dataset()

    print_eda_report(df)

    plot_target_distribution(df)
    plot_age_distribution(df)
    plot_gender_distribution(df)
    plot_chest_pain_distribution(df)
    plot_cholesterol_distribution(df)
    plot_cholesterol_boxplot(df)
    plot_blood_pressure_distribution(df)
    plot_max_heart_rate_distribution(df)
    plot_oldpeak_distribution(df)
    plot_correlation_heatmap(df)
    plot_feature_comparisons(df)

    save_statistical_summary(df)

    print("\n========== EDA COMPLETED ==========")
    print(f"Figures saved in: {FIGURE_DIRECTORY}")
    print(f"Metrics saved in: {METRICS_DIRECTORY}")


if __name__ == "__main__":
    main()
