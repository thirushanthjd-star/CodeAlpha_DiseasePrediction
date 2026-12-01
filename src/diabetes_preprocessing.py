
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. FEATURE CONFIGURATION
# ============================================================

NUMERICAL_FEATURES = [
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

ALL_FEATURES = NUMERICAL_FEATURES.copy()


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
# 3. BUILD PREPROCESSOR
# ============================================================

def build_preprocessor():

    numerical_pipeline = build_numerical_pipeline()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    return preprocessor


# ============================================================
# 4. COMBINE PREPROCESSING WITH A MODEL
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
