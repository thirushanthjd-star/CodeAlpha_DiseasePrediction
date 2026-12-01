
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. FEATURE CONFIGURATION
# ============================================================

NUMERICAL_FEATURES = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
]

CATEGORICAL_FEATURES = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "ca",
    "thal",
]

TARGET_COLUMN = "target"

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# ============================================================
# 2. NUMERICAL PREPROCESSING
# ============================================================

def build_numerical_pipeline():

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    return numerical_pipeline


# ============================================================
# 3. CATEGORICAL PREPROCESSING
# ============================================================

def build_categorical_pipeline():

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return categorical_pipeline


# ============================================================
# 4. COMBINE PREPROCESSING PIPELINES
# ============================================================

def build_preprocessor():

    numerical_pipeline = build_numerical_pipeline()

    categorical_pipeline = build_categorical_pipeline()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return preprocessor


# ============================================================
# 5. COMBINE PREPROCESSING WITH A MODEL
# ============================================================

def build_model_pipeline(model):

    model_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                model,
            ),
        ]
    )

    return model_pipeline
