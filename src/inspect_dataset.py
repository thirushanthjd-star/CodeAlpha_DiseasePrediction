
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. Locate the original Cleveland dataset
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIRECTORY = PROJECT_ROOT / "data" / "raw"

dataset_files = list(
    RAW_DATA_DIRECTORY.rglob("processed.cleveland.data")
)

if len(dataset_files) != 1:
    raise FileNotFoundError(
        "Expected exactly one processed.cleveland.data file. "
        f"Found: {len(dataset_files)}"
    )

DATASET_PATH = dataset_files[0]


# --------------------------------------------------
# 2. Define the original dataset column names
# --------------------------------------------------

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
    "num"
]


# --------------------------------------------------
# 3. Load the original dataset
# --------------------------------------------------

df = pd.read_csv(
    DATASET_PATH,
    header=None,
    names=COLUMNS,
    na_values=["?"],
    skipinitialspace=True
)

print("\n========== DATASET INFORMATION ==========")

print("Dataset path:", DATASET_PATH)
print("Number of records:", df.shape[0])
print("Number of columns:", df.shape[1])

print("\n========== FIRST FIVE RECORDS ==========")

print(df.head())

print("\n========== DATA TYPES ==========")

print(df.dtypes)

print("\n========== DATASET INFORMATION ==========")

df.info()

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

print(
    "\nTotal missing values:",
    df.isnull().sum().sum()
)

print("\n========== DUPLICATE RECORDS ==========")

print(
    "Duplicate rows:",
    df.duplicated().sum()
)

print("\n========== ORIGINAL TARGET DISTRIBUTION ==========")

print(df["num"].value_counts(dropna=False).sort_index())

print("\n========== UNIQUE VALUES ==========")

for column in df.columns:
    print(f"{column}: {sorted(df[column].dropna().unique())}")

print("\n========== NUMERICAL SUMMARY ==========")

print(df.describe())

print("\n========== DATASET INSPECTION COMPLETED ==========")
