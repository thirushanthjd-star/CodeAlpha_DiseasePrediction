
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "breast_cancer"
    / "selected_model.joblib"
)


NUMERICAL_FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]

ALL_FEATURES = NUMERICAL_FEATURES.copy()

TARGET_ENCODING = {
    0: "Benign",
    1: "Malignant",
}

DISCLAIMER = (
    "Educational and research use only. "
    "This model is not a medical diagnostic tool and "
    "must not replace professional medical evaluation. "
    "Probabilities are model outputs, not calibrated "
    "clinical risk estimates."
)


def load_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Selected model not found: {MODEL_FILE}"
        )

    return joblib.load(MODEL_FILE)


def validate_input(input_data):

    if not isinstance(input_data, dict):
        raise TypeError(
            "Input must be provided as a dictionary."
        )

    if not input_data:
        raise ValueError(
            "Input data cannot be empty."
        )

    missing_features = [
        feature
        for feature in ALL_FEATURES
        if feature not in input_data
    ]

    extra_features = [
        feature
        for feature in input_data
        if feature not in ALL_FEATURES
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    if extra_features:
        raise ValueError(
            f"Unexpected features: {extra_features}"
        )

    validated_values = {}

    for feature in ALL_FEATURES:

        value = input_data[feature]

        if isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"{feature} must be numeric, not boolean."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must contain a numeric value."
            )

        if not np.isfinite(numeric_value):
            raise ValueError(
                f"{feature} must be finite."
            )

        if numeric_value < 0:
            raise ValueError(
                f"{feature} cannot be negative."
            )

        validated_values[feature] = numeric_value

    return pd.DataFrame(
        [validated_values],
        columns=ALL_FEATURES,
    )


def predict_breast_cancer(input_data):

    validated_input = validate_input(input_data)

    model = load_model()

    prediction = int(
        model.predict(validated_input)[0]
    )

    probabilities = model.predict_proba(
        validated_input
    )[0]

    return {
        "disease": "Breast Cancer",
        "prediction": prediction,
        "prediction_label": TARGET_ENCODING[prediction],
        "probabilities": {
            TARGET_ENCODING[int(class_label)]: float(probability)
            for class_label, probability
            in zip(model.classes_, probabilities)
        },
        "model_name": "Logistic Regression",
        "model_file": MODEL_FILE.name,
        "disclaimer": DISCLAIMER,
    }
