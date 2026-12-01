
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
    / "processed"
    / "diabetes"
    / "diabetes_cleaned.csv"
)

FIGURE_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "diabetes"
)

METRICS_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "diabetes"
)

FEATURES = [
    "preg",
    "plas",
    "pres",
    "skin",
    "insu",
    "mass",
    "pedi",
    "age",
]

TARGET_COLUMN = "target"

FEATURE_LABELS = {
    "preg": "Number of Pregnancies",
    "plas": "Plasma Glucose Concentration",
    "pres": "Diastolic Blood Pressure",
    "skin": "Triceps Skinfold Thickness",
    "insu": "Serum Insulin",
    "mass": "Body Mass Index (BMI)",
    "pedi": "Diabetes Pedigree Function",
    "age": "Age (Years)",
}

sns.set_theme(style="whitegrid", palette="Set2")


# ============================================================
# 2. LOAD CLEANED DATASET
# ============================================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned Diabetes dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    expected_columns = FEATURES + [TARGET_COLUMN]

    if list(df.columns) != expected_columns:
        raise ValueError(
            "Dataset columns do not match expected Diabetes features."
        )

    if len(df) != 768:
        raise ValueError(
            f"Expected 768 records, found {len(df)}."
        )

    if not set(df[TARGET_COLUMN].dropna().unique()).issubset({0, 1}):
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    return df


# ============================================================
# 3. CREATE OUTPUT DIRECTORIES
# ============================================================

def create_output_directories():

    FIGURE_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    METRICS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )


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
        x=TARGET_COLUMN,
        hue=TARGET_COLUMN,
        order=[0, 1],
        legend=False,
    )

    ax.set_title("Diabetes Target Distribution")
    ax.set_xlabel(
        "Target (0 = Negative, 1 = Positive)"
    )
    ax.set_ylabel("Number of Records")

    for container in ax.containers:
        ax.bar_label(container)

    save_figure("01_target_distribution.png")


# ============================================================
# 6. FEATURE DISTRIBUTIONS
# ============================================================

def plot_feature_distributions(df):

    for index, feature in enumerate(FEATURES, start=2):

        plt.figure(figsize=(9, 5))

        sns.histplot(
            data=df,
            x=feature,
            bins=25,
            kde=True,
        )

        plt.title(
            f"{FEATURE_LABELS[feature]} Distribution"
        )

        plt.xlabel(FEATURE_LABELS[feature])
        plt.ylabel("Frequency")

        save_figure(
            f"{index:02d}_{feature}_distribution.png"
        )


# ============================================================
# 7. FEATURE BOXPLOTS
# ============================================================

def plot_feature_boxplots(df):

    for index, feature in enumerate(FEATURES, start=10):

        plt.figure(figsize=(9, 4))

        sns.boxplot(
            data=df,
            x=feature,
        )

        plt.title(
            f"{FEATURE_LABELS[feature]} Boxplot"
        )

        plt.xlabel(FEATURE_LABELS[feature])

        save_figure(
            f"{index:02d}_{feature}_boxplot.png"
        )


# ============================================================
# 8. MISSING VALUE COUNTS
# ============================================================

def plot_missing_value_counts(df):

    missing_counts = df[FEATURES].isnull().sum()

    missing_counts = missing_counts[
        missing_counts > 0
    ].sort_values(ascending=False)

    if missing_counts.empty:
        print("\nNo missing values found.")
        return

    plt.figure(figsize=(9, 5))

    ax = sns.barplot(
        x=missing_counts.index,
        y=missing_counts.values,
    )

    ax.set_title("Missing Values by Feature")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Missing Record Count")

    for container in ax.containers:
        ax.bar_label(container)

    save_figure("18_missing_value_counts.png")


# ============================================================
# 9. MISSING VALUE PERCENTAGES
# ============================================================

def plot_missing_value_percentages(df):

    missing_percentages = (
        df[FEATURES].isnull().mean() * 100
    )

    missing_percentages = (
        missing_percentages[
            missing_percentages > 0
        ].sort_values(ascending=False)
    )

    if missing_percentages.empty:
        print("\nNo missing-value percentages to plot.")
        return

    plt.figure(figsize=(9, 5))

    ax = sns.barplot(
        x=missing_percentages.index,
        y=missing_percentages.values,
    )

    ax.set_title("Missing Value Percentage by Feature")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Missing Values (%)")

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.1f%%",
        )

    save_figure("19_missing_value_percentages.png")


# ============================================================
# 10. CORRELATION HEATMAP
# ============================================================

def plot_correlation_heatmap(df):

    correlation = df[FEATURES + [TARGET_COLUMN]].corr()

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        center=0,
    )

    plt.title("Diabetes Feature Correlation Heatmap")

    save_figure("20_correlation_heatmap.png")


# ============================================================
# 11. FEATURE COMPARISON BY TARGET
# ============================================================

def plot_feature_comparisons(df):

    for index, feature in enumerate(FEATURES, start=21):

        plt.figure(figsize=(8, 5))

        sns.boxplot(
            data=df,
            x=TARGET_COLUMN,
            y=feature,
            hue=TARGET_COLUMN,
            order=[0, 1],
            legend=False,
        )

        plt.title(
            f"{FEATURE_LABELS[feature]} by Diabetes Target"
        )

        plt.xlabel(
            "Target (0 = Negative, 1 = Positive)"
        )

        plt.ylabel(FEATURE_LABELS[feature])

        save_figure(
            f"{index:02d}_{feature}_by_target.png"
        )


# ============================================================
# 12. STATISTICAL SUMMARY
# ============================================================

def save_statistical_summary(df):

    summary = df[FEATURES].describe().T

    output_path = (
        METRICS_DIRECTORY
        / "eda_statistical_summary.csv"
    )

    summary.to_csv(output_path)

    print(f"\nSaved statistical summary: {output_path}")


# ============================================================
# 13. MISSING VALUE REPORT
# ============================================================

def save_missing_value_report(df):

    report = pd.DataFrame({
        "missing_count": df[FEATURES].isnull().sum(),
        "missing_percentage": (
            df[FEATURES].isnull().mean() * 100
        ).round(2),
    })

    output_path = (
        METRICS_DIRECTORY
        / "missing_value_report.csv"
    )

    report.to_csv(output_path)

    print(f"Saved missing value report: {output_path}")


# ============================================================
# 14. TARGET-WISE STATISTICAL SUMMARY
# ============================================================

def save_target_wise_summary(df):

    summary = (
        df.groupby(TARGET_COLUMN)[FEATURES]
        .agg(["mean", "median", "std"])
        .round(3)
    )

    output_path = (
        METRICS_DIRECTORY
        / "target_wise_statistical_summary.csv"
    )

    summary.to_csv(output_path)

    print(f"Saved target-wise summary: {output_path}")


# ============================================================
# 15. PRINT EDA REPORT
# ============================================================

def print_eda_report(df):

    print("\n========== DIABETES EXPLORATORY DATA ANALYSIS ==========")

    print("\nDataset shape:")
    print(df.shape)

    print("\nDataset columns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nTarget distribution:")
    print(df[TARGET_COLUMN].value_counts().sort_index())

    print("\nTarget percentages:")
    print(
        (
            df[TARGET_COLUMN]
            .value_counts(normalize=True)
            .sort_index() * 100
        ).round(2)
    )

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nMissing value percentages:")
    print(
        (df.isnull().mean() * 100).round(2)
    )

    print("\nFeature statistical summary:")
    print(df[FEATURES].describe().round(3))

    print("\nFeature means grouped by target:")
    print(
        df.groupby(TARGET_COLUMN)[FEATURES]
        .mean()
        .round(3)
    )

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nEDA report completed.")


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    print("\n========== DIABETES EDA STARTED ==========")

    create_output_directories()

    df = load_dataset()

    print_eda_report(df)

    print("\nGenerating visualizations...")

    plot_target_distribution(df)

    plot_feature_distributions(df)

    plot_feature_boxplots(df)

    plot_missing_value_counts(df)

    plot_missing_value_percentages(df)

    plot_correlation_heatmap(df)

    plot_feature_comparisons(df)

    print("\nGenerating statistical reports...")

    save_statistical_summary(df)

    save_missing_value_report(df)

    save_target_wise_summary(df)

    print("\n========== DIABETES EDA COMPLETED ==========")

    print(f"\nFigures directory: {FIGURE_DIRECTORY}")
    print(f"Metrics directory: {METRICS_DIRECTORY}")


if __name__ == "__main__":
    main()
