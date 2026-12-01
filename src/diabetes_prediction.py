
import math
from pathlib import Path

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "diabetes"
    / "selected_model.joblib"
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

# Measurements that may be missing and can be imputed
# by the trained preprocessing pipeline.
OPTIONAL_FEATURES = {
    "plas",
    "pres",
    "skin",
    "insu",
    "mass",
}

# Broad input validation ranges, not diagnostic thresholds.
FEATURE_RANGES = {
    "preg": (0, 20),
    "plas": (1, 300),
    "pres": (1, 200),
    "skin": (1, 100),
    "insu": (1, 1000),
    "mass": (1, 100),
    "pedi": (0, 5),
    "age": (21, 120),
}


def load_diabetes_model():
    """Load the selected trained Diabetes model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Selected Diabetes model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def validate_diabetes_input(input_data):
    """Validate the eight Diabetes model input features."""

    if not isinstance(input_data, dict):
        raise TypeError("Input must be provided as a dictionary.")

    missing_features = set(FEATURES) - set(input_data.keys())
    extra_features = set(input_data.keys()) - set(FEATURES)

    if missing_features:
        raise ValueError(
            f"Missing required features: {sorted(missing_features)}"
        )

    if extra_features:
        raise ValueError(
            f"Unexpected features: {sorted(extra_features)}"
        )

    validated_data = {}

    for feature in FEATURES:
        value = input_data[feature]

        if value is None:
            if feature not in OPTIONAL_FEATURES:
                raise ValueError(
                    f"{feature} is required and cannot be empty."
                )

            validated_data[feature] = float("nan")
            continue

        if isinstance(value, bool):
            raise ValueError(
                f"{feature} must be a numeric measurement."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            raise ValueError(
                f"{feature} must be a valid number."
            )

        if not math.isfinite(numeric_value):
            raise ValueError(
                f"{feature} must be a finite number."
            )

        minimum, maximum = FEATURE_RANGES[feature]

        if not minimum <= numeric_value <= maximum:
            raise ValueError(
                f"{feature} must be between "
                f"{minimum} and {maximum}."
            )

        if feature == "preg" and not numeric_value.is_integer():
            raise ValueError(
                "preg must be a whole number."
            )

        validated_data[feature] = numeric_value

    return validated_data


def predict_diabetes(input_data):
    """
    Generate a Diabetes model prediction.

    Returns the predicted class and model-generated
    class probabilities. These are not calibrated
    clinical risk estimates.
    """

    validated_data = validate_diabetes_input(input_data)

    model = load_diabetes_model()

    input_df = pd.DataFrame(
        [validated_data],
        columns=FEATURES,
    )

    predicted_class = int(model.predict(input_df)[0])

    probabilities = model.predict_proba(input_df)[0]

    classes = list(model.classes_)

    negative_probability = float(
        probabilities[classes.index(0)]
    )

    positive_probability = float(
        probabilities[classes.index(1)]
    )

    return {
        "disease": "Diabetes",
        "predicted_class": predicted_class,
        "prediction": (
            "Positive model output"
            if predicted_class == 1
            else "Negative model output"
        ),
        "class_probabilities": {
            "negative": round(negative_probability, 4),
            "positive": round(positive_probability, 4),
        },
        "model": "Logistic Regression",
        "disclaimer": (
            "Educational and research use only. "
            "This prediction is not a medical diagnosis. "
            "Model probabilities are not calibrated "
            "clinical risk estimates. The underlying "
            "dataset represents women aged 21 and above "
            "from the Pima population, so results may "
            "not generalize to other populations."
        ),
    }
