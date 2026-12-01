
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import (
    ALL_FEATURES,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "selected_model.joblib"

# Allowed category codes from the UCI Cleveland dataset.
VALID_CATEGORIES = {
    "sex": [0, 1],
    "cp": [1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [1, 2, 3],
    "ca": [0, 1, 2, 3],
    "thal": [3, 6, 7],
}


def load_selected_model():
    """Load the saved preprocessing and classification pipeline."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Selected model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def validate_input(input_data):
    """Validate the 13 input features before prediction."""

    if not isinstance(input_data, dict):
        raise TypeError("Input must be provided as a dictionary.")

    provided_features = set(input_data.keys())
    required_features = set(ALL_FEATURES)

    missing_features = required_features - provided_features
    extra_features = provided_features - required_features

    if missing_features:
        raise ValueError(
            f"Missing features: {sorted(missing_features)}"
        )

    if extra_features:
        raise ValueError(
            f"Unexpected features: {sorted(extra_features)}"
        )

    # Convert inputs to numeric values and enforce feature order.
    input_df = pd.DataFrame(
        [input_data],
        columns=ALL_FEATURES,
    )

    for feature in ALL_FEATURES:
        try:
            input_df[feature] = pd.to_numeric(
                input_df[feature],
                errors="raise",
            )
        except (ValueError, TypeError):
            raise ValueError(
                f"{feature} must contain a valid numeric value."
            )

    values = input_df.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Input contains missing or non-finite values."
        )

    # Validate basic numerical domains.
    if not 1 <= input_df.loc[0, "age"] <= 120:
        raise ValueError("Age must be between 1 and 120.")

    for feature in ["trestbps", "chol", "thalach"]:
        if input_df.loc[0, feature] <= 0:
            raise ValueError(
                f"{feature} must be greater than zero."
            )

    if input_df.loc[0, "oldpeak"] < 0:
        raise ValueError("Oldpeak cannot be negative.")

    # Validate categorical values against dataset codes.
    for feature in CATEGORICAL_FEATURES:
        value = float(input_df.loc[0, feature])

        if not value.is_integer():
            raise ValueError(
                f"{feature} must be an integer category code."
            )

        if int(value) not in VALID_CATEGORIES[feature]:
            raise ValueError(
                f"Invalid {feature} value: {value}. "
                f"Allowed values: {VALID_CATEGORIES[feature]}"
            )

    return input_df


def predict_heart_disease(input_data):
    """
    Predict the UCI dataset class using the selected pipeline.

    Class 0: Original target num = 0.
    Class 1: Original target num > 0.

    Probabilities are model estimates, not clinical risk estimates.
    """

    input_df = validate_input(input_data)

    model = load_selected_model()

    prediction = int(model.predict(input_df)[0])

    if not hasattr(model, "predict_proba"):
        raise RuntimeError(
            "The selected model does not support predict_proba."
        )

    probabilities = model.predict_proba(input_df)[0]
    classes = list(model.classes_)

    if 0 not in classes or 1 not in classes:
        raise RuntimeError(
            "The selected model does not contain both expected classes."
        )

    class_0_probability = float(
        probabilities[classes.index(0)]
    )

    class_1_probability = float(
        probabilities[classes.index(1)]
    )

    return {
        "predicted_class": prediction,
        "predicted_class_description": (
            "Class 1: original UCI target num > 0"
            if prediction == 1
            else "Class 0: original UCI target num = 0"
        ),
        "class_0_probability": class_0_probability,
        "class_1_probability": class_1_probability,
        "model_name": "Logistic Regression",
        "model_file": "selected_model.joblib",
        "decision_threshold": 0.5,
        "disclaimer": (
            "Educational prediction only. "
            "Not a medical diagnosis or clinical risk assessment."
        ),
    }
