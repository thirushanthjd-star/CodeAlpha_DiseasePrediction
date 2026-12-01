
from src.prediction import predict_heart_disease


def main():
    print("\n========== PREDICTION PIPELINE TEST ==========")

    # Illustrative example values, not real patient data.
    sample_input = {
        "age": 55,
        "sex": 1,
        "cp": 4,
        "trestbps": 140,
        "chol": 250,
        "fbs": 0,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.5,
        "slope": 2,
        "ca": 0,
        "thal": 3,
    }

    print("\nTesting a valid example...")

    result = predict_heart_disease(sample_input)

    print("\nPrediction result:")
    for key, value in result.items():
        print(f"{key}: {value}")

    probability_sum = (
        result["class_0_probability"]
        + result["class_1_probability"]
    )

    assert abs(probability_sum - 1.0) < 1e-6
    assert result["predicted_class"] in [0, 1]

    print("\nValid input test: PASSED")

    # Test missing feature validation.
    print("\nTesting missing feature validation...")

    invalid_input = sample_input.copy()
    del invalid_input["age"]

    try:
        predict_heart_disease(invalid_input)
        raise AssertionError("Missing feature was not rejected.")
    except ValueError as error:
        print("Expected validation error:", error)

    print("Missing feature test: PASSED")

    # Test invalid categorical code.
    print("\nTesting invalid category validation...")

    invalid_input = sample_input.copy()
    invalid_input["cp"] = 99

    try:
        predict_heart_disease(invalid_input)
        raise AssertionError("Invalid category was not rejected.")
    except ValueError as error:
        print("Expected validation error:", error)

    print("Invalid category test: PASSED")

    print("\n========== ALL PREDICTION TESTS PASSED ==========")


if __name__ == "__main__":
    main()
