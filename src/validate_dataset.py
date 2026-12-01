
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "uci_heart_disease_source"
    / "processed.cleveland.data"
)

COLUMNS = [
    "age", "sex", "cp", "trestbps",
    "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca",
    "thal", "num"
]

if not DATASET_PATH.exists():
    raise FileNotFoundError(DATASET_PATH)

df = pd.read_csv(
    DATASET_PATH,
    header=None,
    names=COLUMNS,
    na_values=["?"],
    skipinitialspace=True
)

print("\n========== DATASET VALIDATION ==========")

# 1. Dataset dimensions
print("\n1. Dataset dimensions")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# 2. Expected dimensions
assert len(df) == 303, "Unexpected number of records"
assert len(df.columns) == 14, "Unexpected number of columns"

print("Expected dimensions verified.")

# 3. Check categorical feature values
allowed_values = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7},
    "num": {0, 1, 2, 3, 4}
}

print("\n2. Categorical value validation")

for column, allowed in allowed_values.items():
    observed = set(df[column].dropna().unique())

    invalid = observed - allowed

    print(f"{column}: ", end="")

    if invalid:
        print("INVALID VALUES:", invalid)
    else:
        print("PASS")

# 4. Basic numerical domain validation
print("\n3. Numerical domain validation")

positive_columns = [
    "age",
    "trestbps",
    "chol",
    "thalach"
]

for column in positive_columns:
    invalid = df[column].dropna() <= 0

    print(
        f"{column}:",
        "FAIL" if invalid.any() else "PASS"
    )

invalid_oldpeak = df["oldpeak"].dropna() < 0

print(
    "oldpeak:",
    "FAIL" if invalid_oldpeak.any() else "PASS"
)

# 5. Missing values
print("\n4. Missing value verification")

print(df.isnull().sum()[df.isnull().sum() > 0])

# 6. Duplicate records
print("\n5. Duplicate records")

print("Duplicates:", df.duplicated().sum())

# 7. Binary target conversion
print("\n6. Binary target distribution")

df["target"] = (df["num"] > 0).astype(int)

print(df["target"].value_counts().sort_index())

print("\nTarget mapping:")
print("0 = No heart disease")
print("1 = Heart disease")

# 8. Original target preservation
print("\n7. Original target values")

print(df["num"].value_counts().sort_index())

print("\n========== VALIDATION COMPLETED ==========")
